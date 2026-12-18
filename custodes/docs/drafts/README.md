# Draft documents

A draft is a document that is not yet released. Every page of a draft carries the DRAFT stamp:

- "DRAFT, pending audits and checks" for the project's own documents (Field Manual revisions, novelty reviews,
  plans);
- "DRAFT: machine review, pending author review" for papers corrected or rewritten by a machine review and not yet
  reviewed by their author.

This folder is where the built PDFs of drafts are filed, so that a draft is never mistaken for a release and an
older draft is never lost when a newer one is built.

## Layout

| Folder | Group | Contents |
|---|---|---|
| `fm/` | `fm` | Field Manual (FM 3-21.LEAN) draft revisions |
| `novelty/` | `novelty` | novelty review drafts |
| `papers/` | `papers` | corrected or rewritten paper editions, one subfolder per paper |
| `plans/` | `plans` | release and phase plans |
| `reviews/` | `reviews` | machine and external reviews, and their summaries |

The groups are declared once, in [`groups.toml`](groups.toml) (name, folder, description, and the source paths that
map to the group). Adding a group is one entry there plus its folder with a short README.

[`MANIFEST.toml`](MANIFEST.toml) records every filed PDF: path, group, source, version, date filed (Arizona time)
and sha256. It is written by `tools/drafts.py register`, never by hand.

## How a draft gets here

- `python tools/drafts.py register <pdf> --group <g> [--source <tex>] [--version <v>]` copies the PDF to
  `docs/drafts/<group>/<stem>_<version or date>.pdf` and records it. Registering the same sha256 again is a no-op.
- The build recipes call `python tools/drafts.py register-built <tex>` after each build: when the source carries the
  DRAFT stamp, its PDF is filed in the group whose `sources` match; an unstamped source is left alone.
- `python tools/drafts.py check` runs in the pre-commit hook (`.githooks/pre-commit`) and in CI
  (`.github/workflows/repo-map.yml`). It fails when a stamped source's built PDF sits outside this folder
  unregistered, when a filed draft no longer matches its sha256, when a released edition's source
  (`docs/manual/errata/released.toml`) carries the DRAFT stamp, or when the manifest names a missing file.

This is git only. Publishing a draft anywhere else (Zenodo) is done by hand when the author asks, never by a hook.

## Superseded, not edited

A filed draft is never changed in place. A newer version of the same document is filed beside the old one, and
the manifest marks the old entry `superseded_by` the new one. Once a document is released, its drafts stay here as
the record of how it got there; the release itself lives with the released editions, without the stamp.
