//! `custodes.cert/1`: the certificate format shared with the Python producer and the Lean bridge.
//!
//! ```text
//! {"schema": "custodes.cert/1", "spec_id": str, "field": "Q" | "QI" | "Fin" | "B",
//!  "data": {name: value}, "sha256": hex(sha256(canonical({schema, spec_id, field, data})))}
//! ```
//! Scalars are strings: a rational is `"p"` or `"p/q"` in lowest terms with q > 1; a Gaussian
//! rational is `[re, im]`. Floats are refused. `canonical` is JSON with sorted keys and no
//! whitespace, non-ASCII written raw: the same bytes as Python's
//! `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
//!
//! Validation checks the envelope (schema, field, sha256) and then the data against its spec
//! (`spec::check_data`: known spec, exact key set, canonical encodings, shapes, triangularity).
//! Whether a certificate's claim holds is decided by the Lean kernel (see `custodes-check`).

pub mod spec;

use custodes_core::{Mat, Q, QI};
use num_bigint::BigInt;
use num_traits::One;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::{self, Write as _};

pub const SCHEMA: &str = "custodes.cert/1";
/// `B`: Boolean certificates (a CNF and its LRAT refutation, family F3b; integers only).
pub const FIELDS: [&str; 4] = ["Q", "QI", "Fin", "B"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError(pub String);

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "schema: {}", self.0)
    }
}
impl std::error::Error for SchemaError {}

fn err<T>(m: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError(m.into()))
}

/// A certificate. `data` is kept as JSON; spec decoders read it.
#[derive(Debug, Clone, PartialEq)]
pub struct Certificate {
    pub spec_id: String,
    pub field: String,
    pub data: Map<String, Value>,
    pub sha256: String,
}

impl Certificate {
    /// Build and seal a certificate.
    pub fn make(spec_id: &str, field: &str, data: Map<String, Value>) -> Self {
        let mut c = Certificate { spec_id: spec_id.into(), field: field.into(), data, sha256: String::new() };
        c.sha256 = c.digest();
        c
    }

    /// Parse and validate (schema, field, no floats, sha256, then the data against its spec).
    pub fn from_json(text: &str) -> Result<Self, SchemaError> {
        let v: Value = serde_json::from_str(text).map_err(|e| SchemaError(format!("json: {e}")))?;
        if let Some(k) = repeated_key(text) {
            return err(format!("key {k:?} is written twice in one object"));
        }
        let Value::Object(o) = v else { return err("certificate is not an object") };
        const ENVELOPE: [&str; 5] = ["schema", "spec_id", "field", "data", "sha256"];
        // The hash does not cover a further key, so anyone could add one to a sealed certificate.
        if let Some(k) = o.keys().find(|k| !ENVELOPE.contains(&k.as_str())) {
            return err(format!("unknown key {k:?}"));
        }
        for k in ENVELOPE {
            if !o.contains_key(k) {
                return err(format!("missing key {k:?}"));
            }
        }
        if o["schema"] != Value::String(SCHEMA.into()) {
            return err(format!("unknown schema {}", o["schema"]));
        }
        let s = |k: &str| o[k].as_str().map(str::to_owned).ok_or_else(|| SchemaError(format!("{k} is not a string")));
        let field = s("field")?;
        if !FIELDS.contains(&field.as_str()) {
            return err(format!("unknown field {field:?}"));
        }
        let Value::Object(data) = o["data"].clone() else { return err("data is not an object") };
        no_floats(&Value::Object(data.clone()))?;
        let c = Certificate { spec_id: s("spec_id")?, field, data, sha256: s("sha256")? };
        if c.digest() != c.sha256 {
            return err("sha256 does not match the canonical content");
        }
        spec::check_data(&c.spec_id, &c.field, &c.data)?;
        Ok(c)
    }

    /// The hashed core `{schema, spec_id, field, data}`.
    pub fn core(&self) -> Value {
        let mut m = Map::new();
        m.insert("schema".into(), SCHEMA.into());
        m.insert("spec_id".into(), self.spec_id.clone().into());
        m.insert("field".into(), self.field.clone().into());
        m.insert("data".into(), Value::Object(self.data.clone()));
        Value::Object(m)
    }

    pub fn digest(&self) -> String {
        let h = Sha256::digest(canonical(&self.core()).as_bytes());
        h.iter().fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
    }

    /// The full certificate as canonical JSON (what is written to disk is free-form; only the
    /// hash is normative).
    pub fn to_json(&self) -> String {
        let mut v = self.core();
        v.as_object_mut().unwrap().insert("sha256".into(), self.sha256.clone().into());
        canonical(&v)
    }
}

/// The first key written twice in one object of `text`, which serde_json has parsed already. It keeps the last of the
/// two values and says nothing: the seal holds, and a person who reads the file sees the first.
pub fn repeated_key(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let mut open: Vec<HashSet<String>> = Vec::new(); // one set per open object or array (an array has no keys)
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' | b'[' => open.push(HashSet::new()),
            b'}' | b']' => {
                open.pop();
            }
            b'"' => {
                let start = i;
                i += 1;
                while b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                if text[i + 1..].trim_start().starts_with(':') {
                    let raw = &text[start..=i];
                    let key = serde_json::from_str(raw).unwrap_or_else(|_| raw.to_owned());
                    if open.last().is_some_and(|seen| seen.contains(&key)) {
                        return Some(key);
                    }
                    if let Some(seen) = open.last_mut() {
                        seen.insert(key);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn no_floats(v: &Value) -> Result<(), SchemaError> {
    match v {
        Value::Number(n) if !(n.is_i64() || n.is_u64()) => err(format!("float {n} refused")),
        Value::Array(a) => a.iter().try_for_each(no_floats),
        Value::Object(o) => o.values().try_for_each(no_floats),
        _ => Ok(()),
    }
}

/// Canonical JSON: sorted keys (by Unicode code point, as Python sorts `str`), no whitespace,
/// Python's escaping with `ensure_ascii=False`.
pub fn canonical(v: &Value) -> String {
    let mut out = String::new();
    write_canonical(v, &mut out);
    out
}

fn write_canonical(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            // Python compares str by code point; Rust's str Ord is byte order on UTF-8, which
            // agrees with code-point order.
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write_canonical(&o[k], out);
            }
            out.push('}');
        }
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------- scalar encodings ----------

pub fn enc_q(x: &Q) -> String {
    if x.denom().is_one() {
        x.numer().to_string()
    } else {
        format!("{}/{}", x.numer(), x.denom())
    }
}

/// Decode a canonical rational string; rejects non-canonical forms ("2/4", "1/1", "-0", "+1", "1.5").
pub fn dec_q(v: &Value) -> Result<Q, SchemaError> {
    let Some(s) = v.as_str() else { return err(format!("not a rational string: {v}")) };
    let bad = || SchemaError(format!("not a canonical rational string: {s:?}"));
    let (num, den) = match s.split_once('/') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) && (t == "0" || !t.starts_with('0'));
    let body = num.strip_prefix('-').unwrap_or(num);
    if !digits(body) || den.is_some_and(|d| !digits(d) || d == "0") {
        return Err(bad());
    }
    let n: BigInt = num.parse().map_err(|_| bad())?;
    let d: BigInt = den.map_or(Ok(BigInt::one()), |d| d.parse()).map_err(|_| bad())?;
    let x = Q::new(n, d);
    if enc_q(&x) != s {
        return Err(bad()); // not in lowest terms, "-0", or "p/1"
    }
    Ok(x)
}

pub fn enc_qi(z: &QI) -> Value {
    Value::Array(vec![enc_q(&z.re).into(), enc_q(&z.im).into()])
}

pub fn dec_qi(v: &Value) -> Result<QI, SchemaError> {
    match v.as_array() {
        Some(a) if a.len() == 2 => Ok(QI::new(dec_q(&a[0])?, dec_q(&a[1])?)),
        _ => err(format!("not a Gaussian rational pair: {v}")),
    }
}

/// A square matrix over ℚ(i) (field "QI").
pub fn dec_mat_qi(v: &Value) -> Result<Mat, SchemaError> {
    let rows = v.as_array().ok_or_else(|| SchemaError("matrix must be a list of rows".into()))?;
    let rows = rows
        .iter()
        .map(|r| {
            r.as_array().ok_or_else(|| SchemaError("matrix row is not a list".into()))?.iter().map(dec_qi).collect()
        })
        .collect::<Result<Vec<Vec<QI>>, _>>()?;
    Mat::from_rows(rows).map_err(|e| SchemaError(format!("matrix shape: {e:?}")))
}

pub fn enc_mat_qi(m: &Mat) -> Value {
    Value::Array(m.rows().iter().map(|r| Value::Array(r.iter().map(enc_qi).collect())).collect())
}
