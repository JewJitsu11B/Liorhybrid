//! `custodiet decide`: the step decisions as a program, for the runner (`python/custodes_cert/stepdecide.py`). It is not
//! in the help, because nobody calls it by hand.
//!
//! It reads one JSON object from standard input and writes one to standard output:
//!
//! ```text
//! {"schema": "custodes.decide/1", "questions": [{"block": "final", "decision": "reuse", "g8-accepts": true, ...}, ...]}
//! {"schema": "custodes.decide.answers/1", "table": SHA256,
//!  "answers": [{"block": "final", "input": "reuse 1 1", "answer": "REUSED"}, ...]}
//! ```
//!
//! The fields of a question are those that the FIELDS line of its block names in the decision table. `input` is the
//! question as it was understood, in the form of the table, so that the caller can see a fact read in the wrong place.
//! `table` is the hash of the decision table this program gives, computed from its own answers for each batch.
//!
//! A batch is answered as a whole or refused as a whole: exit code 2, the reason on standard error, and nothing on
//! standard output. `custodiet decide --table` prints the decision table.
use custodes_core::decide::*;
use custodes_core::decide_table::{table, table_body, Question};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

const ASK: &str = "custodes.decide/1";
const ANSWERS: &str = "custodes.decide.answers/1";
/// More than twice the size of a batch with every input of the table.
const MAX_BYTES: u64 = 64 << 20;

pub fn main(args: &[&str]) -> i32 {
    let out = match args {
        [] => batch(),
        ["--table"] => Ok(table()),
        _ => Err("usage: custodiet decide < BATCH.json, or custodiet decide --table".to_owned()),
    };
    // bytes, not println: a line feed stays one on every platform, and a closed pipe is an error and no panic
    let done = out.and_then(|text| {
        let mut to = std::io::stdout().lock();
        to.write_all(text.as_bytes()).and_then(|()| to.flush()).map_err(|e| format!("cannot write the answer: {e}"))
    });
    match done {
        Ok(()) => 0,
        Err(why) => {
            eprintln!("custodiet decide: {why}");
            2
        }
    }
}

fn batch() -> Result<String, String> {
    let mut raw = Vec::new();
    std::io::stdin().lock().take(MAX_BYTES + 1).read_to_end(&mut raw).map_err(|e| format!("cannot read: {e}"))?;
    if raw.len() as u64 > MAX_BYTES {
        return Err(format!("the batch is larger than {MAX_BYTES} bytes"));
    }
    let text = String::from_utf8(raw).map_err(|e| format!("the batch is not UTF-8: {e}"))?;
    let questions = read_batch(&text)?;
    let answers: Vec<Value> =
        questions.iter().map(|q| json!({"block": q.block(), "input": q.text(), "answer": q.answer()})).collect();
    let hash: String = Sha256::digest(table_body().as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("{}\n", json!({"schema": ANSWERS, "table": hash, "answers": answers})))
}

fn read_batch(text: &str) -> Result<Vec<Question>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("the batch is not JSON: {e}"))?;
    // serde_json keeps the last of two equal keys without a word
    if let Some(k) = custodes_cert::repeated_key(text) {
        return Err(format!("field {k:?} is written twice in one object"));
    }
    let all = Fields::of(&v, "the batch".to_owned())?;
    all.only(&["schema", "questions"])?;
    if all.text("schema")? != ASK {
        return Err(format!("the batch has another schema than {ASK}"));
    }
    let list = all.list("questions")?;
    if list.is_empty() {
        return Err("the batch asks nothing".to_owned());
    }
    list.iter().enumerate().map(|(i, q)| question(&Fields::of(q, format!("question {i}"))?)).collect()
}

/// The fields of one JSON object. Each reader refuses a value of another type or an unknown word.
struct Fields<'a> {
    place: String,
    map: &'a Map<String, Value>,
}

impl<'a> Fields<'a> {
    fn of(v: &'a Value, place: String) -> Result<Self, String> {
        match v {
            Value::Object(map) => Ok(Fields { place, map }),
            _ => Err(format!("{place} is not an object")),
        }
    }

    /// Exactly these fields, none missing and none more.
    fn only(&self, names: &[&str]) -> Result<(), String> {
        if let Some(k) = self.map.keys().find(|k| !names.contains(&k.as_str())) {
            return Err(format!("{}: unknown field {k:?}", self.place));
        }
        names.iter().try_for_each(|k| self.get(k).map(|_| ()))
    }

    fn get(&self, name: &str) -> Result<&'a Value, String> {
        self.map.get(name).ok_or_else(|| format!("{}: field {name:?} is missing", self.place))
    }

    fn wrong(&self, name: &str, want: &str) -> String {
        format!("{}: field {name:?} is not {want}", self.place)
    }

    fn yes(&self, name: &str) -> Result<bool, String> {
        self.get(name)?.as_bool().ok_or_else(|| self.wrong(name, "true or false"))
    }

    fn text(&self, name: &str) -> Result<&'a str, String> {
        self.get(name)?.as_str().ok_or_else(|| self.wrong(name, "a text"))
    }

    fn word<T>(&self, name: &str, of_word: fn(&str) -> Option<T>) -> Result<T, String> {
        of_word(self.text(name)?).ok_or_else(|| self.wrong(name, "one of the known words"))
    }

    fn list(&self, name: &str) -> Result<&'a Vec<Value>, String> {
        self.get(name)?.as_array().ok_or_else(|| self.wrong(name, "a list"))
    }

    /// One object for each item of a list.
    fn each<T>(&self, name: &str, read: fn(&Fields) -> Result<T, String>) -> Result<Vec<T>, String> {
        let item = |(i, v)| read(&Fields::of(v, format!("{}, {name} {i}", self.place))?);
        self.list(name)?.iter().enumerate().map(item).collect()
    }
}

fn question(f: &Fields) -> Result<Question, String> {
    match f.text("block")? {
        "step" => step(f),
        "restored" => {
            f.only(&["block", "source-named", "result", "certificate", "g8-stopped", "g8-zero", "waived-line"])?;
            Ok(Question::Restored { named: f.yes("source-named")?, cert: cert(f)? })
        }
        "g8" => {
            f.only(&["block", "canceled", "runs"])?;
            let run = |g: &Fields| {
                g.only(&["g8-stopped", "g8-zero", "waived-line"])?;
                g8_run(g)
            };
            Ok(Question::G8 { canceled: f.yes("canceled")?, runs: f.each("runs", run)? })
        }
        "receipt" => receipt(f),
        "exit" => {
            f.only(&["block", "verdicts"])?;
            let verdict = |v: &Fields| {
                v.only(&["word", "record"])?;
                // the one text that may be anything: a word that is no verdict is a case of the table, with exit code 1
                Ok(Verdict { word: Status::of_word(v.text("word")?), record: v.yes("record")? })
            };
            Ok(Question::Exit(f.each("verdicts", verdict)?))
        }
        "reuse" => reuse(f),
        "final" => {
            f.only(&["block", "decision", "g8-accepts", "unchanged"])?;
            Ok(Question::Final {
                decision: f.word("decision", Decision::of_word)?,
                g8_accepts: f.yes("g8-accepts")?,
                unchanged: f.yes("unchanged")?,
            })
        }
        other => Err(format!("{}: unknown block {other:?}", f.place)),
    }
}

fn g8_run(f: &Fields) -> Result<G8Run, String> {
    Ok(G8Run { stopped: f.yes("g8-stopped")?, zero: f.yes("g8-zero")?, waived: f.yes("waived-line")? })
}

fn cert(f: &Fields) -> Result<CertFacts, String> {
    Ok(CertFacts {
        result: f.word("result", ResultFile::of_word)?,
        certificate: f.word("certificate", Certificate::of_word)?,
        g8: g8_run(f)?,
    })
}

fn step(f: &Fields) -> Result<Question, String> {
    let record = match f.text("kind")? {
        "record" => true,
        "decide" => false,
        _ => return Err(f.wrong("kind", "decide or record")),
    };
    if f.text("start")? != "ran" {
        f.only(&["block", "kind", "start"])?;
        return Ok(Question::Step { record, facts: StepFacts::NotStarted(f.word("start", NotStarted::of_word)?) });
    }
    f.only(&[
        "block",
        "kind",
        "start",
        "stopped",
        "exit",
        "reused-line",
        "tool-step",
        "result",
        "certificate",
        "g8-stopped",
        "g8-zero",
        "waived-line",
    ])?;
    let facts = RunFacts {
        stopped: f.yes("stopped")?,
        exit: f.word("exit", Exit::of_word)?,
        reused_line: f.yes("reused-line")?,
        tool: f.yes("tool-step")?,
        cert: cert(f)?,
    };
    Ok(Question::Step { record, facts: StepFacts::Ran(facts) })
}

fn receipt(f: &Fields) -> Result<Question, String> {
    match f.text("receipt")? {
        "absent" => {
            f.only(&["block", "receipt"])?;
            return Ok(Question::Receipt(Receipt::Absent));
        }
        "found" => {}
        _ => return Err(f.wrong("receipt", "absent or found")),
    }
    f.only(&[
        "block",
        "receipt",
        "report-wanted",
        "report-there",
        "problems",
        "release-field",
        "signers-file",
        "plain-lines",
        "release-lines",
        "namespace",
        "pin",
        "signature",
        "principal",
        "key-in-signature",
        "signer-field",
    ])?;
    let signer = ReleaseFacts {
        signers: f.yes("signers-file")?,
        plain: f.yes("plain-lines")?,
        lines: f.word("release-lines", Count::of_word)?,
        space: f.yes("namespace")?,
        pin: f.yes("pin")?,
        signature: f.yes("signature")?,
        principal: f.yes("principal")?,
        key: f.yes("key-in-signature")?,
        named: f.yes("signer-field")?,
    };
    Ok(Question::Receipt(Receipt::Found(Found {
        wanted: f.yes("report-wanted")?,
        report: f.yes("report-there")?,
        problems: f.yes("problems")?,
        body: f.word("release-field", Body::of_word)?,
        signer,
    })))
}

fn reuse(f: &Fields) -> Result<Question, String> {
    f.only(&[
        "block",
        "mode",
        "listed",
        "signer",
        "inputs",
        "entry",
        "signature",
        "names",
        "key",
        "verdict",
        "record-only",
        "evidence",
        "doubt",
    ])?;
    Ok(Question::Reuse(ReuseFacts {
        mode: f.word("mode", Mode::of_word)?,
        listed: f.yes("listed")?,
        signer: f.yes("signer")?,
        inputs: f.yes("inputs")?,
        entry: f.word("entry", Entry::of_word)?,
        signature: f.word("signature", EntrySignature::of_word)?,
        names: f.yes("names")?,
        key: f.yes("key")?,
        verdict: f.word("verdict", EntryVerdict::of_word)?,
        record_only: f.yes("record-only")?,
        evidence: f.yes("evidence")?,
        doubt: f.yes("doubt")?,
    }))
}

#[cfg(test)]
mod tests {
    use super::read_batch;
    use serde_json::{json, Value};

    fn ask(q: &Value) -> Result<(String, String), String> {
        let all = read_batch(&json!({"schema": "custodes.decide/1", "questions": [q]}).to_string())?;
        Ok((all[0].text(), all[0].answer()))
    }

    /// One accepted question of each block that has facts of its own.
    fn good() -> Vec<Value> {
        vec![
            json!({"block": "step", "kind": "decide", "start": "ran", "stopped": false, "exit": "0", "reused-line": false,
                   "tool-step": true, "result": "read", "certificate": "written", "g8-stopped": false, "g8-zero": true,
                   "waived-line": false}),
            json!({"block": "restored", "source-named": true, "result": "read", "certificate": "written",
                   "g8-stopped": false, "g8-zero": true, "waived-line": false}),
            json!({"block": "receipt", "receipt": "found", "report-wanted": true, "report-there": true, "problems": false,
                   "release-field": "true", "signers-file": true, "plain-lines": true, "release-lines": "1",
                   "namespace": true, "pin": true, "signature": true, "principal": true, "key-in-signature": true,
                   "signer-field": true}),
            json!({"block": "reuse", "mode": "warm", "listed": true, "signer": true, "inputs": true, "entry": "read",
                   "signature": "valid", "names": true, "key": true, "verdict": "PASS", "record-only": false,
                   "evidence": true, "doubt": false}),
            json!({"block": "final", "decision": "reuse", "g8-accepts": true, "unchanged": true}),
        ]
    }

    /// The names of the fields, by what each one alone does when it is bad. A reader that takes one field for another
    /// gives another answer here, even if the caller makes the same mistake.
    #[test]
    fn each_field_is_read_in_its_place() {
        let answers = ["PASS", "accept", "ACCEPT", "reuse", "REUSED"];
        for (q, want) in good().iter().zip(answers) {
            assert_eq!(ask(q).unwrap().1, want);
        }
        let changed = |block: usize, field: &str, to: Value| {
            let mut q = good()[block].clone();
            q[field] = to;
            ask(&q).unwrap()
        };
        for (field, place) in [("stopped", 2), ("reused-line", 4), ("g8-stopped", 8), ("waived-line", 10)] {
            assert_eq!(changed(0, field, json!(true)).0.split(' ').nth(place), Some("1"), "{field}");
        }
        assert_eq!(changed(0, "tool-step", json!(false)).0, "decide ran 0 0 0 0 read written 0 1 0");
        assert_eq!(changed(0, "g8-zero", json!(false)).0, "decide ran 0 0 0 1 read written 0 0 0");
        assert_eq!(changed(1, "source-named", json!(false)).0, "0 read written 0 1 0");
        assert_eq!(changed(1, "g8-zero", json!(false)).0, "1 read written 0 0 0");
        for (field, why) in [
            ("signers-file", "release-no-signers"),
            ("plain-lines", "release-not-plain"),
            ("namespace", "release-namespace"),
            ("pin", "release-pin"),
            ("signature", "release-signature"),
            ("principal", "release-principal"),
            ("key-in-signature", "release-key"),
            ("signer-field", "release-named"),
            ("report-there", "no-report"),
        ] {
            assert_eq!(changed(2, field, json!(false)).1, format!("REFUSE {why}"));
        }
        assert_eq!(changed(2, "problems", json!(true)).1, "REFUSE problems");
        assert_eq!(changed(2, "report-wanted", json!(false)).0, "found 0 1 0 true 1 1 1 1 1 1 1 1 1");
        for (field, to, why) in [
            ("mode", json!("cold"), "cold"),
            ("listed", json!(false), "not-listed"),
            ("signer", json!(false), "no-signer"),
            ("inputs", json!(false), "no-inputs"),
            ("entry", json!("absent"), "no-entry"),
            ("signature", json!("missing"), "signature"),
            ("names", json!(false), "names"),
            ("key", json!(false), "key"),
            ("verdict", json!("REUSED"), "verdict"),
            ("record-only", json!(true), "record-only"),
            ("evidence", json!(false), "evidence"),
            ("doubt", json!(true), "doubt"),
        ] {
            assert_eq!(changed(3, field, to).1, format!("run {why}"));
        }
        assert_eq!(changed(4, "g8-accepts", json!(false)).1, "RUN");
        assert_eq!(changed(4, "unchanged", json!(false)).1, "ERROR");
    }

    #[test]
    fn lists_are_read_in_any_order_and_number() {
        let run = |s: bool, z: bool, w: bool| json!({"g8-stopped": s, "g8-zero": z, "waived-line": w});
        let g8 = |runs: Value| ask(&json!({"block": "g8", "canceled": false, "runs": runs})).unwrap();
        assert_eq!(g8(json!([])), ("0 -".to_owned(), "SKIP".to_owned()));
        assert_eq!(g8(json!([run(false, true, true), run(false, true, false)])).0, "0 010 011");
        assert_eq!(g8(json!([run(true, true, false)])), ("0 110".to_owned(), "FAIL".to_owned()));
        let exit = |vs: &[(&str, bool)]| {
            let list: Vec<Value> = vs.iter().map(|(w, r)| json!({"word": w, "record": r})).collect();
            ask(&json!({"block": "exit", "verdicts": list})).unwrap()
        };
        assert_eq!(exit(&[]), ("-".to_owned(), "1".to_owned()));
        assert_eq!(exit(&[("ERROR", true), ("PASS", false)]), ("PASS r:ERROR".to_owned(), "0".to_owned()));
        assert_eq!(exit(&[("pass", true), ("PASS", false)]), ("PASS r:?".to_owned(), "1".to_owned()));
    }

    #[test]
    fn a_field_more_or_less_or_of_another_type_is_refused() {
        for q in good() {
            for field in q.as_object().unwrap().keys() {
                let mut less = q.clone();
                less.as_object_mut().unwrap().remove(field);
                assert!(ask(&less).is_err(), "{field} left out of {q}");
                for other in [json!(null), json!(1), json!("1 "), json!([true]), json!({}), json!("True")] {
                    let mut wrong = q.clone();
                    wrong[field] = other;
                    assert!(ask(&wrong).is_err(), "{wrong}");
                }
            }
            let mut more = q.clone();
            more["remark"] = json!(true);
            assert!(ask(&more).is_err(), "{more}");
        }
        // a step that did not run has no facts of a run, and an absent receipt says nothing
        assert!(ask(&json!({"block": "step", "kind": "decide", "start": "no-tool", "stopped": false})).is_err());
        assert!(ask(&json!({"block": "receipt", "receipt": "absent", "problems": false})).is_err());
    }
}
