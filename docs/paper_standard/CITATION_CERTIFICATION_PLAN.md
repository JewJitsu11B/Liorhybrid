# Citation certification: a plan built on Custodiet

Status: draft plan, 20 Dec 2026. Nothing here is implemented. Paths are relative to the repository root.

## 1. Problem

`docs/paper_standard/check_refs.py` checks form only: required fields per entry type, a warning for a
missing DOI, and that every `\cite` key exists. `run_battery.sh` calls it as one row
(`run check_refs ...`, inside the LaTeX block). Nothing checks that a DOI resolves to the work named, that a
quoted span appears in the source, that the source supports the sentence, or that a translation is faithful.
The citation ledger `custodes/docs/CITATIONS_VALIDATED.md` does this by hand. Its codes
(`E` exists, `V` volume/year/pages, `D` DOI resolves, `C` supports the claim, `P` pinpoint) are the levels
below, written down by a person and never certified.

`docs/papers/gaza_information_asymmetry/references.bib` (64 entries) shows the range: DOI articles
(`akerlof1970`), books without DOIs (`cohen1972`), translated books (`sartre1946`), archival PDFs on CAIN/PRONI
(`nio1985`), news URLs, a film (`kurosawa1950`), and user-supplied screenshots in `figs/`
(`thread_ar.png`, `thread_mt.png`, `wedding_captions.png`, ...). One entry already shows a defect that form
checks cannot see. `euronews2023` gives `howpublished = {... 28 Nov. 2023}`, but its URL path is
`/2023/11/29/`. L2 would have to settle which date is right.

## 2. What Custodiet already provides (from the code)

| Mechanism | Where | What the citation work reuses |
|---|---|---|
| Canonical JSON + sha256 envelope | `custodes/python/custodes_cert/schema.py` (`canonical`: sorted keys, no whitespace, `ensure_ascii=False`; `digest` hashes `schema, spec_id, field, data`; `checked` refuses a stale hash) | The same `canonical()` and seal. Not the same envelope: `checked` accepts only `field in {"Q","QI","Fin","B"}` |
| A second schema beside `custodes.cert/1` | `custodes/python/custodes_cert/toolcert.py` (`custodes.toolcert/1`: its own key list, sha256 over every other key with `schema.canonical`) | The model for a new `custodes.citecert/1`, kept separate from the math envelope |
| Spec registry by prefix | `custodes/python/custodes_cert/specs.py` (`SPECS` dict, `get`); families extend it with `_specs.SPECS.update(...)` (`specs_sat.py`, `specs_voting.py`, ...) | Not for citations: a `Spec` must `render` Lean. Citations get their own `CITE_LEVELS` registry |
| Validate / recheck / check layers | `custodes/python/custodes_cert/api.py` (`validate`, `recheck`, `check`); CLI dispatch in `custodes/rust/custodes-cli/src/main.rs` (`["cert","validate",f]`, ...) | A parallel `["cite", ...]` match arm and a `cite.py` API with the same Response shape |
| Gates supervised by G0 | `custodes/gates/gates.toml` (`[[gate]] id, script, fixtures, arg, case_file`); `custodes/gates/g0_meta.py` requires at least one `fail` and one `pass` case per gate, exit 1/0, and every `expect` line in the output (caught for the right reason) | A new `CITE` gate with `gates/fixtures/cite/<case>/expect` |
| Corruption suite (A/B) | `custodes/gates/g5_certs.py` (value corruptions must reach and be refused by the deciding layer; structural ones refused before it, "an ERROR here means something other than the kernel caught it"). `custodes/python/custodes_cert/selftest.py`: `FAMS = [integrity, numeric, type, encoding, shape, schema, semantic]`, every B except the naive tamper re-sealed so the hash cannot be what catches it, and `VALIDATE_MUST_CATCH` | The same discipline: planted citation faults, re-sealed, each refused at the level that owns it |
| Step registry | `custodes/steps.toml` (`custodes.steps/1`: `needs`, `timeout_s`, `fixtures`, `scope`, `kind = "decide" \| "record"`) | New steps `cite-form`, `cite-offline`, `cite-judgment` |
| Record-only verdicts | `steps.toml` header on `kind`; release logic `judgeK` in `custodes/lean/Custodes/Policy/Gate.lean` (line ~570) | Considered for L4 and rejected (section 4) |
| Pins (G7) | `custodes/gates/g7_pins.py`: toolchain, 40-hex commits, "declared Python packages are installed at exactly the declared versions" | Pin pybtex, the Unicode database (`unicodedata.unidata_version`, 15.1.0 here) and the normalisation table version |
| Scope (G8) | `custodes/gates/g8_scope.py` (`scope_actual == scope_declared`, file hashes match the tree, signature); per-family claims/limits in `custodes/gates/g8_family_scope.toml`, enforced by `famscope_check.py` ("a new kind cannot ship without its scope text") | A `[[family]] id="citations"` whose `limits` say what a citation certificate does not claim |
| Signatures | `custodes/python/custodes_cert/sign.py` (`ssh-keygen -Y`, per-namespace `NAMESPACES`, `keys/allowed_signers`) | New namespaces `custodes.citecert/1` and `custodes.citejudgment/1` |
| Sandbox: no network | `gates.toml` SANDBOX: a producer that "opens a connection (A10)" is refused | Fetching has to be a separate, explicit online step; certificates are checked offline |
| Reuse by content key | `custodes/python/custodes_cert/reuse.py` (full 64-hex key over exact inputs; a missing input is an error), `passledger.py` | Offline checks are reusable. Live network answers never are |
| Inert sidecar text | `custodes/python/custodes_cert/api.py` `_inert` (sidecar values are "never keys, never instructions") | Retrieved web text and post text are stored as inert data. This matters because L4 may involve a model |

Note: the doc header of `selftest.py` says 47 certificates and about 3,100 B copies, while `custodiet --help`
says 28 and about 750. Check this before quoting either number.

## 3. Design principles

1. **Fetch online, check offline.** `cite fetch` is the only command that touches the network. It writes
   pinned artifacts: the Crossref JSON, the source snapshot or its hash, and the retrieval time. Every check
   after that is a deterministic function of files in the paper folder, so it can be reused, signed and run
   in the sandbox.
2. **One certificate per citation instance**, meaning one (sentence, source, locus) triple. Not one per bib
   key. A source cited for three claims gets three L3/L4 records under one shared L1/L2 record.
3. **Levels are cumulative and stated, not inferred.** A certificate declares `target_level`. A level it does
   not reach is SKIP, never PASS, as with the existing exit-3 rule in `custodiet run`.
4. **Judgment is signed, never computed into a PASS.** L4 and the semantic half of L5 are records of a named
   reviewer's verdict, signed in their own namespace.
5. **Store hashes and short excerpts, not sources.** Excerpts are capped (default 300 characters or 50 words
   per locus). Full text stays outside the repository (see section 8).

## 4. Levels

For each level below: the fields, which checks are mechanical and which are judgment, the planted faults
for the self-test, and where it plugs in.

### L0 Form (existing)
- **Fields:** the bib entry itself.
- **Mechanical:** everything. `check_refs.py` as it is, plus new type tables for `misc`, `techreport` and the
  exhibit types: `url` plus `urldate` required for web sources, and a `howpublished` date that agrees with
  the URL date path when both are present (this catches `euronews2023`).
- **Planted faults:** a dropped `year`; a `\cite` to a missing key; URL and `howpublished` dates that
  disagree.
- **Plugs into:** the existing `check_refs` row. It moves into `cite form` so there is one entry point.

### L1 Existence and metadata
- **Fields:** `doi`, `crossref_sha256` (hash of the stored Crossref response), `crossref_file`, and the
  `match` fields `title`, `authors[]`, `year`, `container`, `volume`, `pages`, each with a verdict
  (`exact` | `normalised` | `mismatch`). For non-DOI items, `identifier` holds an ISBN, WorldCat/OCLC,
  a CAIN/PRONI reference or an archive.org id, plus `record_source`.
- **Mechanical:** `cite fetch` calls `https://api.crossref.org/works/{doi}` (HTTP 200 from this sandbox,
  checked 2026-12-20) and stores the JSON. `cite check` compares the bib entry to the stored JSON offline:
  NFC + casefold + LaTeX-brace stripping for titles, surname plus initials for authors, and an exact year.
  The year is `issued`, with the reprint/translation case allowed by `origyear`.
- **Judgment:** books and archives without a registry record (`cohen1972`, `orwell1945`). L1 is then
  `attested`, with reviewer id and record source. That mirrors the ledger's "secondary records only" status.
- **Planted faults:** a DOI with one digit changed (resolves to another work or 404s); year swapped
  (`1970` to `1971`); first and second authors swapped; a misattributed author (correct title, another
  person's surname); a stored Crossref JSON edited and re-sealed (caught by the `crossref_sha256` mismatch).
- **Plugs into:** `CITE` gate fixtures. G7 pins the matcher version. L1 network answers are not reused;
  the offline comparison is.

### L2 Retrieval and pinning
- **Fields:** `url`, `retrieved_utc`, `archive_url` (Wayback/archive.today), `content_sha256` (raw bytes
  retrieved), `text_sha256` (the extracted text after the pinned extractor), `extractor` (name and version,
  e.g. `pdftotext 24.x`, from poppler, already in the battery), `media_type`. For events:
  `event_date_claimed` and `event_date_evidence` (the earliest dated capture or upload).
  For screenshots: `image_sha256`, `capture_utc`, `platform`, `post_url` if known, `captured_by`, and a
  `redactions[]` log (`{region: [x,y,w,h], reason, pre_sha256, post_sha256}`), so the published image
  traces back to the unredacted original held privately.
- **Mechanical:** hashes are recomputed from the files present. The redaction chain must close
  (`pre` of step n+1 = `post` of step n; the last `post` = the published figure's sha256). Archive capture
  times must come before the paper's date.
- **Judgment:** whether a screenshot is authentic. Hashing proves only that the bytes did not change after
  capture. `provenance_note` records what is known (who captured it, from which account, and any
  independent sighting).
- **Planted faults:** one byte of the figure flipped; a redaction step missing from the chain; a misdated
  video, in the pattern of the Euronews fact-check (`euronews2023`) where footage presented as one event and
  date predates it (`event_date_claimed` after the earliest capture must be refused); a snapshot swapped for
  a later edited version of the page with the old `text_sha256` kept.
- **Plugs into:** G8 style tree-hash check (`custodes/python/custodes_cert/treehash.py`) for figures under
  `figs/`. Signature under `custodes.citecert/1`.

### L3 Locus and verbatim match
- **Fields:** `locus` (`page`, `para`, `line`, `timestamp` `mm:ss`, or a `char_range` into the extracted
  text), `quote` (as printed in the paper, capped excerpt), `quote_in_source` (as in the source),
  `match_mode` (`exact` | `normalised`), `normaliser` (the version of a pinned rule set), and `offset`.
- **Mechanical:** extract the sentence and quote from the `.tex` (keyed by a `\citecert{id}` macro or a
  sidecar mapping a label to the sentence). Check that the quote occurs at `offset` in the pinned
  extracted text, exactly or after normalisation. Normalisation rules, each versioned and each with a test:
  - all scripts: Unicode NFC; collapse whitespace; curly to straight quotes; soft hyphen and line-break
    hyphen removed; ellipsis `…` matches `...` only where the paper marks an elision `[...]`;
  - Arabic: remove tashkeel (U+064B–U+065F, U+0670) and tatweel U+0640; unify alef forms
    (أ إ آ ٱ to ا) only in `normalised` mode; ta marbuta / ha and alef maqsura / ya kept distinct by
    default (folding them is an option recorded in the certificate, because it can change meaning); fold
    Arabic-Indic and Eastern digits to ASCII; strip bidi controls (U+200E/F, U+202A–U+202E, U+2066–U+2069);
  - Hebrew: remove niqqud and cantillation (U+0591–U+05C7); final forms (ך ם ן ף ץ) folded only in
    `normalised` mode; geresh/gershayim versus ASCII `'`/`"` unified;
  - the certificate records which rules fired, so a reader can see how far the match was from exact.
- **Planted faults:** one word changed in the quote; a word deleted with no `[...]`; the right quote at the
  wrong page; a quote spliced from two non-adjacent passages; an Arabic quote that matches only if ta
  marbuta is folded while the certificate claims `exact`; a hidden RLO character in a Hebrew quote.
- **Plugs into:** `CITE` gate; Hypothesis property tests for the normaliser (idempotence; never maps two
  strings that differ in base letters to the same output outside the declared folds); Lean (section 6).

### L4 Support
- **Fields:** `claim_sentence` (verbatim from the `.tex`, with its sha256), `claim_scope` (what the sentence
  asserts: who, when, how many, causal or descriptive), and `verdict` (`entails` | `partially` |
  `not_addressed` | `contradicts`). Also `rationale`, `reviewer` (a principal in `keys/allowed_signers`),
  `reviewed_utc`, and optional `model_assist` (model id, prompt hash, model verdict), which is always
  advisory. Signed under `custodes.citejudgment/1`.
- **Mechanical:** that a signed judgment exists for the current `claim_sentence` sha256 and the L3 record.
  Editing the sentence invalidates the judgment, as G4 does with statement fingerprints
  (`custodes/gates/g4_registry.py`). Also that the reviewer is allowed the namespace, and that the model
  verdict is never the only verdict.
- **Judgment:** the verdict itself. The release rule: `contradicts` is FAIL; `not_addressed` is FAIL;
  `partially` passes only with the sentence's hedge recorded; no judgment is SKIP. **Never auto-PASS.**
  Record-only (`kind = "record"`) was rejected: a contradicting source must be able to stop a release.
- **Planted faults:** a judgment signed for an earlier wording of the sentence; a judgment whose only
  verdict comes from `model_assist`; a reviewer key not in `allowed_signers`; a claim that strengthens
  "some Gazans protested" to "Gazans broadly reject Hamas" over an unchanged `entails`.
- **Plugs into:** a new step `cite-judgment` (`kind = "decide"`, exit 3 when judgments are missing).

### L5 Translation fidelity (multilingual exhibits)
- **Fields:** `source_lang`, `original` (the excerpt, with its sha256 tied to L3), and `translations[]`,
  each `{target_lang, text, translator, method: human|MT(engine,version)|post-edited, date}`. Also
  `back_translation` `{text, translator}` (independent of the forward translator), `disagreements[]`
  (`{span, readings[], resolution}`), `dialect_note` (e.g. Gazan Levantine versus MSA), and
  `reviewer_signoff` (signed, as in L4).
- **Mechanical:** every exhibit has a translation for each language the paper prints (EN/AR/HE). Forward
  and back translators differ. `original` matches the L3-pinned text byte for byte after NFC. An MT method
  records engine and version. Every open disagreement is shown in the figure caption (string check against
  the `.tex`).
- **Judgment:** fidelity. The reviewer must sign; a back-translation alone does not prove fidelity.
- **Planted faults:** one content word replaced with a near-antonym, in the pattern of the reported
  machine-translation incident in the task brief ("rifles" rendered as "burdens"). Verify that incident
  independently before citing it in the paper; it is not in `references.bib`. Also: a back-translation
  copied from the forward translator; an Arabic `original` that differs from the pinned screenshot OCR by
  one letter; a disagreement resolved in the certificate but missing from the caption.
- **Plugs into:** `cite-judgment` for the signoff, the `CITE` gate for the mechanical part, and Pint-style
  "N/A" handling in the battery for papers with no multilingual exhibits.

## 5. File layout, schema, CLI

```
docs/papers/<paper>/
  references.bib
  cite/
    cite.toml                 # paper-level: target_level per key, normaliser version, excerpt cap
    sources/<key>.toml        # L1/L2 record per source (one per bib key)
    sources/<key>.crossref.json
    instances/<id>.json       # custodes.citecert/1: one per (sentence, source, locus)
    judgments/<id>.json(.sig) # custodes.citejudgment/1
    exhibits/<fig>.toml       # L2 screenshot provenance + L5 translations
custodes/python/custodes_cert/cite.py, cite_norm.py, cite_fetch.py
custodes/gates/cite_check.py, gates/fixtures/cite/<case>/{expect, case.toml, ...}
custodes/lean/Custodes/Cite/Match.lean
```

Instance certificate (`custodes.citecert/1`; sealed with `schema.canonical`; every string NFC before
hashing, because `canonical` uses `ensure_ascii=False` and would otherwise hash look-alike Arabic and Hebrew
strings differently):

```json
{"schema": "custodes.citecert/1", "id": "s4.2-euronews2023-a", "key": "euronews2023",
 "target_level": 4,
 "claim": {"tex": "main.tex", "label": "sent:fake-protest", "sha256": "…"},
 "source": {"file": "sources/euronews2023.toml", "sha256": "…"},
 "locus": {"char_range": [1840, 1962], "para": 6},
 "quote": "…", "match_mode": "normalised", "normaliser": "cite-norm/1",
 "judgment": {"file": "judgments/s4.2-euronews2023-a.json", "sha256": "…"},
 "sha256": "…"}
```

Source record (`sources/<key>.toml`): `[l1] doi, crossref_sha256, match = {...}`;
`[l2] url, archive_url, retrieved_utc, content_sha256, text_sha256, extractor, event_date_claimed, event_date_evidence`.

CLI (Python first, then a Rust match arm next to `["cert", ...]` in `custodes-cli/src/main.rs`):

```
custodiet cite form    <paper_dir>                 # L0 (absorbs check_refs.py)
custodiet cite fetch   <paper_dir> [--keys k,..]   # the only online command: Crossref, snapshots, archive
custodiet cite check   <paper_dir> [--level N]     # offline L1-L3 + mechanical L4/L5; exit 0/1/2/3
custodiet cite judge   <paper_dir> <id> --verdict entails --rationale "…"   # signs a judgment
custodiet cite report  <paper_dir>                 # per-level table for Appendix A
custodiet cite selftest                            # A/B suite over planted citation faults
```

## 6. What Lean can and cannot add

**Can:** certify the checker's logic on the data the certificate carries. Examples: the normaliser is
idempotent and only folds the declared character classes, proved over `List Char` for the rule tables. The
level lattice and release rule (`contradicts`/`not_addressed` refuse; a missing judgment is never PASS) can
be added to the policy proofs in `custodes/lean/Custodes/Policy/Gate.lean`, alongside `judgeK`. For one
instance, `decide +kernel` can check that `normalise quote` is an infix of `normalise window`, where `window`
is the excerpt around the locus that the certificate carries.

**Cannot:** check sha256 of a full PDF in the kernel at any useful speed, so hashes stay in Python and Rust.
It cannot establish that the excerpt *is* what the source says: that rests on L2's hash and the fetch. It
cannot establish that the source is true, that the reviewer judged well, or that a translation is faithful.
The `g8_family_scope.toml` entry has to say this in its `limits`: "a citation certificate does not state
that the source is accurate", "an L4 verdict is a signed human judgment, not a proof", and "a hash proves the
bytes did not change after capture, not that the capture is authentic".

## 7. Integration

- **run_battery.sh:** replace the single `check_refs` row with `cite-form` (L0), `cite-offline` (L1–L3
  and mechanical L5, from stored artifacts, no network), and `cite-judgment` (L4/L5 signoffs). Each is PASS,
  FAIL or N/A via `BATTERY_NA`. A paper below its declared `target_level` reports SKIP with counts, never
  PASS. `cite fetch` stays out of the battery because the battery must run offline.
- **Appendix A:** add a citation table under the battery table, with one row per level:
  `level | instances | PASS | FAIL | SKIP | attested-only | notes`. Also an exhibit table with
  `figure | image sha256 (12 hex) | languages | translators | open disagreements`.
- **PAPER_STANDARD.md §7/§9:** add the three tools to the battery list, and a checklist item: "every
  quotation is at L3; every empirical claim resting on a single source is at L4; every non-English exhibit
  is at L5".
- **Ledger:** `CITATIONS_VALIDATED.md` rows become generated views of the certificates.

## 8. Roadmap (person-days, one engineer familiar with the repo)

| Phase | Content | Effort |
|---|---|---|
| P0 | Schema `custodes.citecert/1`, `cite form` (L0 + URL/date agreement), sign namespaces, `CITE` gate with five fail and one pass fixtures under G0 | 3 |
| P1 | L1: fetch + offline Crossref matcher; non-DOI `attested` path; G7 pins | 4 |
| P2 | L2: snapshot hashing, archive links, screenshot redaction chain, event-date check | 4 |
| P3 | L3: `cite-norm/1` (Latin, Arabic, Hebrew), Hypothesis properties, locus extraction from `.tex` | 6 |
| P4 | L4/L5 judgment records, signing, invalidation on sentence change, battery wiring, Appendix A tables | 5 |
| P5 | `cite selftest` A/B suite (about 20 fault kinds × the Gaza paper's 64 keys), Lean `Cite/Match.lean` + policy lemma, G8 family scope text | 6 |
| P6 | Pilot on `docs/papers/gaza_information_asymmetry`; fix the `euronews2023` date; backfill judgments | 3 + reviewer time |

Total about 31 engineer-days plus reviewer time. Reviewer time is the real cost of L4/L5.

## 9. Risks

- **Link rot and silent edits.** Mitigation: archive at fetch time and keep `content_sha256` of what was
  read. A later refetch with a different hash is reported as `source changed`, not as a failure of the
  paper.
- **Paywalls.** L2/L3 for paywalled articles depend on institutional access. Record `access = "institutional"`
  and the hash of the local copy. Reviewers without access can verify only L1.
- **Network allowlist.** Only `api.crossref.org` is confirmed here. News sites, archive.org and CAIN may be
  blocked, so fetch may have to run on the author's machine. The offline design tolerates this.
- **Copyright.** Store hashes, metadata and capped excerpts (quotation for criticism and review). Do not
  store full texts, full song lyrics or full images of third-party posts beyond what the paper itself
  reproduces. Unredacted screenshots stay off the repository, with only their hashes recorded.
- **Ethics and privacy of posters.** The redaction log must follow the paper's stated guidelines (`franzke2020`).
- **Translation from OCR.** OCR of Arabic and Hebrew screenshots is error-prone. Treat it as an extractor
  with a pinned version, and require human confirmation of `original`.
- **Model-assisted judgments.** Prompt injection from retrieved text. Pass it as inert data (as `api._inert`
  does) and never let a model verdict stand alone.
- **False confidence.** A green citation table can read as "the paper is true". The Appendix A caption must
  repeat the limits in section 6.

## 10. Open questions

1. Granularity: should every sentence with a `\cite` need an instance, or only quotations and empirical
   claims? (Proposal: quotations and empirical claims; framing citations stay at L1.)
2. A sentence-anchor macro (`\citecert{id}`) or a sidecar map? The macro is robust to edits but changes the
   LaTeX.
3. Who may sign L4/L5 for this paper, and is one reviewer enough for `contradicts`-adjacent claims about the
   conflict, or are two independent reviewers needed?
4. How `origyear`, translations and reprints (e.g. `sartre1946`) are matched at L1.
5. Should a refetch that changes `text_sha256` invalidate L3/L4 automatically, or only flag them?
6. Does the citation family belong in the pip package (`custodiet-scientiam`) or only in this repository's
   paper standard?
