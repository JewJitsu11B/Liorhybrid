# Key custody (v0.1.8, mechanism 3; decisions 1 and 2)

Custodiet signs what it produces with `ssh-keygen -Y` (OpenSSH 8.2 or later): tool certificates, run reports, run
receipts, audit receipts, declaration certificates (G3 under `--release`), lemma certificates (the Cert Library of
Alexandria) and challenge locks. A signature is a detached `<file>.sig` beside the file, made over the
file's exact bytes under a namespace that names what the file is. Verification is offline and needs only the public
keys committed in the repository. Code: `python/custodes_cert/sign.py`.

## The keys

| Key | Held by | Signs (namespaces) | Where the private key lives |
|---|---|---|---|
| Battery key | the machine that runs batteries | `custodes.toolcert/1`, `custodes.runreport/1`, `custodes.receipt/1`, `custodes.declcert/1`, `custodes.lemmacert/1` | `~/.config/custodes/keys/battery`, or the path in `$CUSTODES_SIGNING_KEY` |
| Release key | the author, alone | `custodes.toolcert/1`, `custodes.runreport/1`, `custodes.receipt/1`, `custodes.declcert/1` of release runs (the runner signs a whole run with one key, and G3 under `--release` signs the declaration certificates of the imported cone with it) | wherever the author keeps it; never on a machine that runs producers |
| Challenge owner key | the statement owner | `custodes.challenge-lock/1` | wherever the owner keeps it; never readable by a producer |

The runner signs with one key per run: `$CUSTODES_SIGNING_KEY` if set, else the battery key. For a release run the
author sets `CUSTODES_SIGNING_KEY` to the release key. Since v0.1.8.1 (A4) the runner checks this itself: a release
receipt must verify as the principal `release@author` of `keys/allowed_signers`, or it is neither written nor
accepted (`runner.release_receipt_problem`). Because `keys/allowed_signers` lives in the checkout, the
`release@author` line is in turn trusted only if its key matches the fingerprint pinned outside every checkout (next
section). The test `tests/test_allowed_signers.py` checks that the release key is allowed every namespace a release
run signs.

## The release fingerprint pin

Decision of 18 December 2026 ("Option a"). Anyone who can edit a checkout can edit `keys/allowed_signers`: without a
pin, an attacker key put on the `release@author` line would sign a release receipt that verifies, with the right
principal. The pin closes this.

- **Where it lives:** `~/.config/custodes/release.fpr`, on every machine that makes or accepts release runs, outside
  every checkout. `$CUSTODES_RELEASE_FPR` overrides the path; it exists for the test suite, which never reads
  the real pin, and for the publish workflow (below).
- **What it holds:** one line, the SHA256 fingerprint of the release public key as `ssh-keygen -lf` prints it. Either
  the whole line (`256 SHA256:... release@author (ED25519)`) or its `SHA256:...` field alone is accepted.
- **Who makes it:** the author, by hand. No tool and no run creates or changes it; `tools/keys_howto.sh` prints the
  command:

      ssh-keygen -lf <release key>.pub | cut -d' ' -f2 > ~/.config/custodes/release.fpr
      chmod 644 ~/.config/custodes/release.fpr

- **What is checked** (`python/custodes_cert/release_pin.py`; the runner's early check before a release run, the
  write-time check of a release receipt, `--accept-receipt`, the preflight's `release pin` check of a release run and,
  since v0.1.9.1, the publish check `releasegate.py` all call the same function). Each refusal names its reason:

  | Reason | When |
  |---|---|
  | `release key fingerprint pin missing` | no pin file: a release run is refused before any step runs (exit 2) |
  | `release fingerprint pin malformed` | not exactly one non-blank line holding exactly one `SHA256:` fingerprint |
  | `release fingerprint pin writable by others` | the pin file or its folder is group- or world-writable |
  | `release fingerprint pin inside the checkout` | the pin path lies inside the checkout it guards |
  | `release key differs from the pinned fingerprint` | the key on the one `release@author` line has another fingerprint |
  | `allowed_signers is not in the plain form` | a line of `keys/allowed_signers` has another form than the one below |
  | `release receipt not signed by the pinned key` | the key inside the receipt's signature is not the pinned key |

  The preflight reports the first five reasons with its `preflight: ` prefix, and a line in another form as `preflight:
  release key differs from the pinned fingerprint` with the line in its detail. Non-release runs never read the pin.
- **The publish workflow** (`.github/workflows/pypi.yml`) checks a signed receipt with `releasegate.py` on GitHub's
  machine. It takes the pin from the repository variable `RELEASE_KEY_PIN` of the public mirror (Settings, Secrets and
  variables, Actions, Variables), whose value is the fingerprint alone, `SHA256:...`. Only the owner is to set
  it; GitHub lets every collaborator of the mirror do so. Unset or different, a signed release is refused. When the
  release key is changed, the variable is changed with the pin. The variable guards against another key in
  `keys/allowed_signers`. It does not guard against a changed workflow file or a changed check (`python/custodes_cert`)
  in the tag's commit; for both the owner's approval of the `pypi` environment stands.
  A publication under the owner's sign-off reads neither the signatures nor the pin.

The namespace `custodes.wrapperresult/1` is for the regression results that a rule in
`python/custodes_cert/keycompat.py` cites (`WRAPPER_RULES`). Such a result is signed by the battery run that ran the
regression test, never by a person who edits a file. No key in `keys/allowed_signers` is allowed this namespace yet,
so every such rule is refused until the author approves adding it to the battery key's list.

Rules that the code enforces:
- A private key is refused when it lies inside the checkout (`sign.signing_key`, and `python -m custodes_cert.sign
  sign` refuses a key inside the signed file's checkout).
- A principal verifies only for the namespaces listed for it in `keys/allowed_signers`. The battery key cannot sign a
  challenge lock, and the owner key cannot sign a tool certificate.
- A signature made for one namespace never verifies as another (the planted cases of G8 and G4 check this).
- Once `keys/allowed_signers` exists, signing is mandatory for that checkout: the runner stops before any step when
  no usable key is found, an unsigned or badly signed file is refused for a named reason, and a release run in a
  checkout without `keys/allowed_signers` is refused.

## Files in the repository

- `keys/allowed_signers`: one line per principal, in one plain form of the OpenSSH allowed-signers format:
  `principal namespaces="ns1,ns2" ssh-ed25519 AAAA...`
  with single blanks, no quotes around the principal, no list, no pattern, no further option, no comment behind the key,
  printable ASCII only and LF line ends. An empty line and a line that begins with `#` are skipped. ssh-keygen reads
  more forms than this; every release check refuses the whole file for them, because a second key could otherwise stand
  for `release@author` in a form that the check does not see.
- `keys/revoked`: one public key per line (`ssh-ed25519 AAAA...`), passed to `ssh-keygen -Y verify -r`. A signature by
  a revoked key does not verify, whatever it signs and whenever it was made.

Both files are public. Changing either is a reviewed commit like any other; a change to `keys/allowed_signers` that
adds a principal or widens a namespace list needs the author's approval.

## Creating the keys

Nothing in the repository creates a real key. `tools/keys_howto.sh` prints the commands; the holder runs them.

    ssh-keygen -t ed25519 -C battery@<host> -f ~/.config/custodes/keys/battery
    ssh-keygen -t ed25519 -C release@<author> -f <a path the author chooses>

The battery key may have an empty passphrase only on a machine whose user account is the only one that runs
batteries; otherwise it carries a passphrase held by `ssh-agent`. The release key always carries a passphrase.

## Rotation

Rotating the release key means changing `keys/allowed_signers` and the pin together: the new `release@author` line
and the new `~/.config/custodes/release.fpr` (on every machine that makes or accepts release runs) name the same key.
Until both are changed, every release run and every release receipt is refused with `release key differs from the
pinned fingerprint`, which is the fail-closed state. Release receipts signed by the old key are no longer accepted
once the pin names the new one. The battery and owner keys have no pin.

1. Make the new key.
2. Add its line to `keys/allowed_signers` (same principal name with a suffix, for example `battery-2027@<host>`).
3. Run one battery with the new key and confirm `custodiet verify <report dir>` holds.
4. Move the old public key to `keys/revoked` and remove its line from `keys/allowed_signers`, in one commit.

Receipts signed by the old key stop verifying at step 4. That is intended: a reused verdict must be at least as
authenticated as a fresh one, so old audit receipts are recomputed cold after a rotation.

## Loss or compromise

Revoke at once (step 4 above, without waiting for a replacement). Until a new key is listed, a signed checkout cannot
run, which is the fail-closed state. For the release key, also delete `~/.config/custodes/release.fpr` (no release is
then possible anywhere) and make a new pin only with the new key. A compromised release key also means every release since the compromise is
re-examined: its receipts are re-verified against a battery re-run on a clean machine.

## Verification

    custodiet verify <report dir>          # receipt.json and report.json of one run, for this checkout
    python -m custodes_cert.sign verify --kind toolcert --root . <file>

G8 verifies every tool certificate before reading it; `run_gates.py` and the GUI verify a run's receipt before
showing its verdicts; G4 verifies the challenge lock.
