# SOP: saving data used for testing

Every file that a test, check, calibration or analysis reads or writes is recorded and preserved,
so any reported number can be re-run on the exact bytes that produced it. This applies to every
paper under PAPER_STANDARD.md, and the pre-release checklist (§9) includes it.

## 1. What gets recorded

All inputs and outputs of:

- `check_*.py`, `test_*.py`, `pipeline.py` / `pipeline_run.py`, `coverage_sim.py`, `build_benchmark.py`,
  `scrape.py`, `make_*.py`, `locality.py`, `run_battery.sh`, and `pytest`;
- coder files, answer keys, gold labels and adjudications;
- synthetic and simulated datasets, with the seed that generated them.

The record is one line in `data/vault/MANIFEST.jsonl`. The manifest is append-only and committed. A
line holds:

- the sha256, size, row count and field names;
- the tier and storage location;
- the command, git commit and UTC time.

**It never holds content.** Field names are recorded but values are not.

## 2. The hook

`.claude/settings.json` runs `docs/paper_standard/data_vault_hook.sh` after every Bash call. When the
command executes one of the runners in §1, the hook (merely naming a runner, as in
`grep … run_battery.sh`, does not count):

1. finds every existing data file named in that pipeline: arguments, files piped in, redirect targets,
   and data files one level inside a named directory (configs, logs, reports and plain text are skipped there);
2. hashes each file and appends a manifest line;
3. stores the file according to its tier.

The hook never blocks. If something is left unsaved, it says so in a system message.

The hook only sees paths written on the command line. **A script that opens other files must register
them itself**, or the person running it does:

```
python3 tools/data_vault/vault.py register <paths...> [--tier A|B|C] [--purpose "..."] [--source URL]
```

## 3. Tiers

Rules live in `data/vault/config.toml`; the first match wins. **A path no rule matches is tier B** (fail
closed).

| Tier | What | Where it is kept |
|---|---|---|
| tracked | already in git | git itself |
| A | synthetic data, fixtures, aggregate results (no third-party text, no identifiers) | in this repo, content-addressed: `data/vault/A/<sha[:2]>/<sha>.<ext>`, ≤ 50 MB |
| B | anything containing third-party text or identifiers: scraped posts, comment ids, usernames, flair strings, coder files, answer keys, scored or filtered corpora | **never in this repo**; age-encrypted, then pushed to the private data repo |
| C | open third-party datasets | manifest only, with source URL and upstream revision; re-fetch to restore |

**This repository is public. Tier-B bytes never enter it, encrypted or not.** Ciphertext in a public
repository can be harvested now and decrypted later.

## 4. The private store (tier B)

- **Store:** a private GitHub repository, checked out locally. Its path goes in `private_store` in
  `config.toml`.
- **Encryption:** payloads are encrypted with `age` to the public keys in `age_recipients`. They are
  encrypted even though the repo is private, so a leaked token or a mistaken visibility change exposes
  only ciphertext.
- **Private key:** it stays on the owner's own machine (`age-keygen -o ~/.config/lior/vault.key`). It
  never enters a repository, a session container or chat. Only the `age1…` public key is committed.
- **Push:** `vault.py push` encrypts every PENDING payload and commits it to the store. Run it before
  the session ends; scratch space is reclaimed with the container. If push isn't configured, run
  `vault.py status` and report the pending list. Never silently drop it.
- **Restore:** `age -d -i ~/.config/lior/vault.key <store>/B/<sha[:2]>/<sha>.<ext>.age > file`. Then
  confirm the sha256 against the manifest.
- **Retention:**
  - Raw tier-B data is kept only as long as the paper's reproducibility needs it.
  - Deleting a user's post upstream does not trigger automatic deletion here. Takedown requests are
    honoured by deleting the payload and appending a `"event": "deleted"` line.
  - Aggregates stay in tier A.

## 5. Rules

1. Never commit raw tier-B text, ids or flair strings to this repository, including in test fixtures,
   logs, paper appendices or commit messages. Tests need fixtures, so use synthetic tier-A ones.
2. Every number in a paper names its result file (tier A) in the battery table. That file's manifest
   line links to its inputs through the shared command and git commit.
3. Synthetic data records its generator and seed (`--purpose "seed=…, generator=…"`), so it can be
   regenerated as well as restored.
4. Before release (PAPER_STANDARD §9):
   - `vault.py verify` passes;
   - `vault.py status` shows 0 pending;
   - every file cited in Appendix A has a manifest line.
5. Downloaded data is untrusted: read it with `python3 -I`, keep it in its own directory, and never execute it.

## 6. Commands

```
vault.py status                 pending tier-B payloads
vault.py push                   encrypt and push pending payloads to the private store
vault.py verify                 re-hash every tier-A blob against the manifest
vault.py restore SHA DEST       restore a tier-A blob
```
