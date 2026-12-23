# Anonymization decision log

Decisions under `docs/paper_standard/DATA_SOP.md` for third-party text that appears verbatim in the paper.
One entry per excerpt. The paper carries no name, handle, address, link or platform identifier with any of them.

| Excerpt | Source frame | Class | Tests applied | SOP outcome | Decision | Action | Date |
|---|---|---|---|---|---|---|---|
| x014 (Appendix D.9, Table `excerpts`) | r/Israel comment | private individual, public post | identifiers removed; length under 30 words; no name, link or handle | Recommended (paraphrase or withhold) | Not applied. The author decided to quote the wording verbatim, because the paper's claim is about where the codebook draws a boundary and a paraphrase would move it. | Quoted one sentence; removed all identifiers. Original kept in the protected archive. | 2026-12-21 |
| x098 | r/Israel comment | private individual, public post | same | Recommended | Not applied, same reason. | Quoted two fragments joined by an ellipsis. | 2026-12-21 |
| x152 | right-wing Israeli Telegram channel post | channel operator, public broadcast | same | Recommended | Not applied, same reason. The Hebrew fragment is quoted without the channel's name or the link in the post. | Quoted one fragment with the author's English rendering. | 2026-12-21 |
| Appendix G, Figure `voice_frame` (frame at 25 s) | video supplied by the author, Arabic burned-in subtitles | private individual, public post | face and head masked; channel name and logo masked; no name, handle or link visible; low resolution | Required (face of a private individual) | Applied: solid masks over the face and head and over the channel's name and logo. The slogan banner and the subtitle are left, as they are the content analysed. The video file stays out of the repositories. | Masked frame added at the author's instruction. | 2026-12-21 |

## Not run

The linkability test (searching the exact wording to see whether it leads back to an author) was not run. A verbatim quotation of a short public post can be found by a full-text search, so these authors are potentially re-identifiable. The author accepted that for these three excerpts.

## Posts excluded from quotation

Posts that name individuals, and any post whose wording could not be separated from a name or link, are not quoted.

## Protected archive

Originals, opaque identifiers, coder files, adjudications and the identifier map are tier B (third-party text). They are not in the public repository. Their SHA-256 hashes are in `data/vault/MANIFEST.jsonl`. The encrypted deposit has not yet been made (`data/vault/config.toml` has no recipient key and no private store).

## Author confirmation (2026-12-21)

The author confirmed in writing: verbatim wording in the paper; the source data stays out of public repositories. This settles the quoted-excerpt decision above. It does not authorize a push. The linkability test remains unrun, and the encrypted deposit remains pending (no recipient key, no private store).

## Author instruction (2026-12-21): faces in the G2b collage

The author instructed that the faces in the G2b collage (a card that asserts it shows Hamas leaders; identity unverified) are not to be masked. Reasons given: they are public figures and the objects of scrutiny, and the group depicted does not retaliate against them. The masks over those faces were removed in `figs/cards.png` from the original capture (pixel-identical outside the former mask boxes). The poster's name and avatar stay masked, as do the G1 speaker's face, private commenters' names and avatars, and the two G3 overlay lines. The no-near-miss rationale (presumed irreversible harm from the group depicted) does not apply to the persons in the collage. `figs/redact.py` was updated to match.

## Channel name in Appendix G.1 (2026-12-21)

The name of the channel that carried the video was removed from the text of Appendix G.1, to match the mask over it in Figure `voice_frame`. The author can restore it.
