# SOP: deciding whether and how to anonymize third-party material

Scope: any figure, table, quotation, transcript, dataset or metadata in a paper or deposit that
reproduces content made by someone other than the author. Applies before every upload.

Basis (the same tests a research-ethics board or data-protection reviewer applies):
- AoIR, *Internet Research: Ethical Guidelines 3.0* (Franzke et al., 2020): ethics is judged case by
  case; the expectations of the venue, the vulnerability of the people, and the harm if identified all
  count; public availability does not by itself settle it.
- GDPR Recital 26 and Article 29 Working Party Opinion 05/2014 on anonymisation (WP216): a person
  is identifiable if singled out, linked or inferred by any means reasonably likely to be used. Three
  tests: **singling out**, **linkability**, **inference**.
- Nissenbaum, *Privacy in Context* (2010): contextual integrity. Moving a post out of its venue into a
  paper changes the audience and can break the norms under which it was shared.
- Markham, "Fabrication as ethical practice" (2012): when a verbatim quote can be traced, paraphrase
  or alter it.
- The author's **no-near-miss** standard: harm is presumed, and a slip counts as an incident whether
  or not anyone was identified. Legal terms are analogies only; this SOP is not legal advice and does
  not decide which law applies.

## 1. Inventory every element
List each item in every figure, caption, table, appendix, bibliography note, filename and file
metadata. Include: faces, bodies and distinctive clothing or tattoos; names; handles; page and channel
names; avatars; the audio or "original sound" line; locations and place tags; dates and times; engagement
counts; verbatim text; image watermarks; EXIF, PDF and Office metadata; alt text; commit messages.

## 2. Classify each person or account
| Class | Rule |
|---|---|
| **A. Public figure acting in role** (officials, candidates, spokespeople) | Not required. Quote the public statement, cite the primary source. |
| **B. Organization or outlet** (newsroom, agency, institution, verified organizational page) | Not required. Name the outlet, not its staff, unless the byline is the cited source. |
| **C. Private individual** | Any direct identifier is **required** to remove. |
| **D. At-risk individual** (dissenters under armed-group or state threat, minors, victims, informants, anyone for whom exposure could mean violence) | Treated as C, plus the stricter test in section 3. |
| **E. Unknown** | Treat as C. An account that cannot be shown to be an organization is not one. |

Bylines of professional journalists on cited articles, and authors of cited scholarship, are class A/B.

## 3. Identifiability tests (run each; one "yes" is enough)
1. **Singling out.** Can a reader pick out one person from what is shown (face, name, handle, avatar,
   page name, distinctive voice or clothing, a unique combination)?
2. **Linkability.** Can the item be joined to another record? Test it: search the verbatim text, reverse
   image search, search the page name. If it returns the source account, the item is linkable.
3. **Inference.** Can a reader infer who it is from context (place, date, event, role, relationship)?
4. **At-risk test (class D).** Treat verbatim text, avatars and mask edges as identifiers: a recipient with
   local knowledge may know the writer by style or content. Prefer paraphrase or a described-not-shown
   treatment.

## 4. Harm and context
Record the venue's audience (public page, restricted comments, closed group), the sensitivity of the
content (political, religious, sexual, criminal, health), the power asymmetry, and whether exposure is
reversible. Higher sensitivity or an at-risk class raises the bar; a public venue never lowers it for
class C or D.

## 5. Decide
| Outcome | When |
|---|---|
| **Required** | Class C/D/E and any identifier found by tests 1-3; any face or body of a private person; any account name or avatar that is not clearly an organization. |
| **Recommended** | No identifier by tests 1-3 but a residual route exists (verbatim text of a private person that is searchable or distinctive; mask edges close to the subject). Apply unless it would destroy the evidence the exhibit exists to show; if kept, record why. |
| **Not needed** | Class A/B in role, or content with no personal identifier and no residual route. |

The author may be stricter than this table. The author may not be looser for class C, D or E.

## 6. Method
- Cover, do not blur or pixelate: both can be reversed or partly read. Use an opaque flat fill drawn on a
  **flattened** copy (the pixels underneath are gone).
- Extend the mask beyond the feature. Leave no hair line, ear, jaw, partial letters or avatar edge.
- Mask repeats of the same identifier (the page name often appears twice: header and audio line).
- Remove identifiers from captions, running text, tables, bibliography notes, filenames, alt text and commit messages.
- Strip metadata and re-check the PDF's Info fields.
- Keep unmasked originals out of every repository (public or private); store them age-encrypted in a
  private store only.
- Describe what was masked (for example, "uploader page name masked"); never describe it in a way that
  identifies it (no "the page named for ...").
- Do not republish a masked item's counts or timestamps if they narrow the search.

## 7. Verify (before every upload)
1. View every figure at full resolution; inspect mask edges and every corner.
2. Check the mask is opaque: sample pixels inside each mask; one colour, alpha 255, no recoverable layer.
3. Extract the PDF text and grep for names, handles, `@`, `u/`, `t.me/`, URLs, and non-Latin personal names.
4. Run the verbatim-text search test (section 3.2) for each quoted comment, where the platform allows it.
5. Read the PDF metadata and the figure files' metadata.
6. Second reader (or a fresh pass) checks the decision log below against the paper.

## 8. Record the decision
Keep a decision log in the paper's repository (item, class, tests, outcome, reason, action, date).
List the open items (Recommended and not applied) for the author's decision. The paper's ethics note
must say what was masked and the standard applied.

## 9. Escalate
Stop and ask the author when: a class D person could be identified by any route; an item cannot be
masked without destroying the evidence; a stakeholder (the person, a platform, a funder) objects; or
the venue's terms forbid republication.

## Limits
Anonymization lowers identifiability; it does not guarantee it, because linkage depends on outside
data. The procedure establishes that each decision was made by stated tests, not that harm is
impossible.
