# The library of lemma certificates

This folder holds lemma certificates (schema `custodes.lemmacert/1`) that were certified on first use and
promoted from a signed run. It is optional: every answer the Cert Library of Alexandria gives is the same with
this folder present, absent or switched off (`CUSTODES_LIBRARY=off`); only the time to the answer differs,
because a lemma not found here is certified cold into the local cache.

Status: layout and tooling only. No certificates are committed yet; the first pin set will be promoted from a
signed run with the battery key once the namespace `custodes.lemmacert/1` is in `sign.NAMESPACES`.

## Layout

```
library/
  <pinset>/                       lean-<toolchain>-mathlib-<7 hex>-<16 hex>
    INDEX.jsonl                   one line per module file: file, count, sha256, label
    INDEX.jsonl.sig
    custodes/<Module/Path>.jsonl  one certificate per line, sorted by declaration
    custodes/<Module/Path>.jsonl.sig
    mathlib/...
    physlib/...
    core/...                      Init, Lean, Std, Batteries and the other Lake packages
```

`<pinset>` ends with the first 16 hex of the sha256 over the canonical JSON of the toolchain, the Mathlib commit
and the Physlib commit (`custodes_cert.library.pinset`). A pin set is used only when it equals the environment's;
a certificate is used only when it also audits clean against the current pins, closure hash included. The label
in `INDEX.jsonl` is `kernel+replay` when every certificate in the file records PASS from both kernels (Lean's
kernel and nanoda on the exported closure), otherwise `indexed`.

## Verifying a file offline

Each `.sig` is an `ssh-keygen -Y sign` signature over the file's exact bytes in namespace `custodes.lemmacert/1`,
by a key listed in `keys/allowed_signers` of the checkout:

```
f=library/<pinset>/mathlib/Mathlib/Data/Matrix/Mul.jsonl
p=$(ssh-keygen -Y find-principals -s "$f.sig" -f keys/allowed_signers)
ssh-keygen -Y verify -f keys/allowed_signers -I "$p" -n custodes.lemmacert/1 -s "$f.sig" < "$f"
sha256sum "$f"      # equals the sha256 recorded for it in INDEX.jsonl
```

`custodiet library fetch ARCHIVE` does all of this for every file of every pin set in an archive before it
unpacks anything, and refuses the whole archive on one failure.

## Certificates stored as they are made

What the kernels accept is written to the local store (`~/.cache/custodes/alexandria`, or `CUSTODES_ALEXANDRIA`)
at once, under `accepted/` (ruling R040). A store inside the checkout is refused. On native Windows there is no default,
since it would lie on the system drive: set `CUSTODES_ALEXANDRIA`. This folder of the repository is not touched.

```
accepted/
  certificates/<sha256>.json    a tool certificate that `custodes_cert.run` or `custodes_cert.api check` accepted
  verdicts/<key>.json           its verdict (custodes.acceptedcert/1): spec, Lean source hash, axioms, toolchain,
                                pins, provenance, UTC time, and the Lean text that was checked
  modules/<key>.jsonl           a Lean module (custodes.modulecert/1): one line per declaration
```

**All of it is unsigned, and every record says so. An unsigned record never counts for a release or for reuse:** no
gate, release step or reuse path reads `accepted/`. A record shows that a check was made on this machine. It cannot
show that nobody wrote it by hand.

A tool certificate is stored by the command that accepts it. If storing fails, the verdict and the exit code stay
the same, and stderr says `ACCEPTED BUT NOT STORED` with the reason and the command that stores it. A Lean module is
stored by one command, run from the `custodes` folder with `PYTHONPATH=python`:

```
python3 -m custodes_cert.certstore module Paper.Main --project DIR --out PAPER_DIR
python3 -m custodes_cert.certstore check PAPER_DIR/Paper.Main.modulecert.jsonl
python3 -m custodes_cert.certstore missing
```

- `module` needs a built module. It exports the module with its closure and both kernels check all of it, in a
  child process that reuses nothing and has no signing key. The source it records must be the text that lake's build
  trace (the `.trace` file beside the `.olean`) says was built; a file named with `--source` is held to the same. The
  `.olean` files must be those the trace says the build left: lake does not notice a replaced one. They must also be
  the ones that Lean loads: a package that has a module of the same name comes first, and the check is refused then.
  Each must have been built on the imports that its source names: code of the project that runs during the build can put
  a module on others, with a `propext` that says `False`.
- The certificate is about the declarations in its lines. The source is named by its hash. What the source's text means
  is decided by the notations and macros of the project, and `module` reads no statement from it: a project can have
  `theorem T : 1 = 2` declare `True`. A theorem certificate, below, holds the statement itself. A theorem of the source that
  the module does not hold is named as `not covered`. The source is read as text for this, so three kinds are missed:
  one that a macro declares; one after an interpolated string with an escaped quote inside `{ }`; and one whose name the
  module already holds for another reason, a field of a structure for example. Only the declarations in the lines were
  checked.
- `check` runs no Lean. It recomputes every key and source hash and refuses a changed statement, name, kind,
  dependency, pin or source, a theorem of the source that is not in the file (compared by full name), and a duplicate
  or dropped line. Each record holds the hash of all of itself, so any edited field is refused; a forger who computes
  that hash again is stopped only where a field can be derived. A package that is given by a path and builds into a
  folder of its own (`buildDir` or `leanLibDir` in its lakefile) is not among the recorded sources: `check` does not
  notice when it changes. `module`, run again, does.
- A tool record holds the Lean text that was checked, and `check` compares its hashes, result and certificate with that
  text. Whether this checkout's emitter still gives the same text is a separate state: `another emitter` (or `no
  emitter`) is said by `check` and `missing`, and the record stands.
- The key of a tool record covers every input of the verdict, the pins of the kernel binaries among them. After a
  change of a pin or of the emitter, checking the same certificate again writes a second record beside the first.
- `missing` runs no Lean. It names every built module and accepted certificate with no stored record, and the
  command that stores it; a theorem certificate, once storing it has failed. It compares contents, not dates. A file
  checked with `lake env lean FILE` leaves no `.olean` file, so it cannot be listed.

In a Claude Code session the hooks of `.claude/settings.json` (`custodes_cert.certhook`) do the same after each
command that builds Lean or runs a certificate. At the end of a turn they ask, once per item, for what is new since the
session began and not stored; that includes what another session builds in the same checkout. They never hold a turn
twice: what appears after that is asked for at the end of the next one. They never start a kernel. A cloud machine is
not kept: there a stored module is listed as `not kept`, and named once at the end of a turn, until a copy is committed
and pushed. The command it gives copies the stored file; no kernel runs again.

A theorem certificate (`python3 -m custodes_cert.lemmacert certify DECL`) goes to `lemmas/`, unsigned. It passes the
same checks as a unit of gate G3, the comparison of the export with the `.olean` environment included, and it reuses
nothing. If it cannot be stored, the same is said as for a tool certificate, and `missing` names it until it is stored.

- DECL itself must be among the declarations that the kernels read, and `axioms` are those of that export.
- The statement is read from the `.olean` files by a program that runs no code of the project. It uses the notations of
  Lean itself only, because a project's notation can print `True` as `False`; a sum of Mathlib reads
  `s.sum fun x => f x`.
- It is read twice: from the modules named, and from the root module that the kernels read. Code of the project runs while
  that one is compiled, and could give it another DECL. A second declaration of a name that Lean has, `propext` or `Eq` for
  example, is refused both times.
- A name can be written like a statement, `«1 = 2»`. Lean leaves the quotes away in some cases (a `✝` in the name, a private
  name, a name made by a macro, one after `#` or `?`). A statement with such a name is refused, and one with control or
  format signs (Unicode classes Cc, Cf, Zl and Zp), which nobody sees or which turn the text around. Not found are other
  signs without a shape of their own (U+034F, U+3164, U+FE00), spaces of another kind, and letters of two alphabets that
  look alike.
- `statement_pp` leaves out instances and implicit arguments, as always in Lean, and with a suitable instance `2 + 2 = 5`
  is true. `statement_full` is the same statement with everything shown. Where a text is too long for Lean's printer,
  `⋯` stands for the rest.
- The file holds the hash of all of itself. An edited one does not count as stored, nor does one in which a field stands
  twice, and the next `certify` writes it again.

Both commands refuse a project or package that has modules named like the toolchain's (`Init`, `Std`, `Lean`, `Lake` and
others), because Lean would load those instead, and an axiom that is only written like a permitted one, such as
`axiom «Quot.sound» : False`. `module` also refuses a module that begins with `prelude`: without Lean's own `Init` it can
have a `propext` and an `=` of its own.

## Choosing whether to use it

Not recommended for normal use: the library exists for the maintainer and for rapid evaluation by others.

- At setup: pip cannot ask questions, so the first `custodiet` command run in a terminal asks once,
  default N, and stores the answer in `~/.config/custodes/setup.toml` (`library = "declined"` or
  `"accepted"`, with the date). It never asks without a terminal on stdin and stdout, under `CI=true`, or with
  `--non-interactive`; then the answer is N for that run and nothing is stored. `custodiet library setup` asks
  again. Accepting fetches nothing unless `library_source = "..."` is set in that file; otherwise it prints how
  to run `custodiet library fetch`. No host is contacted by default.
- Unanswered means off.
- At run time: `CUSTODES_LIBRARY=off` or `on` overrides the stored answer. Off: nothing is read from this
  folder or from the user's library dir.
- The PyPI package does not contain this folder (the wheel ships the `custodiet` binary and
  `python/custodes_cert` only).
- A clone without it: `git clone --filter=blob:none --sparse <repo>`, then
  `git sparse-checkout set --no-cone '/*' '!/custodes/library/'`.
- `custodiet library status` lists the pin sets found here and in the user's library dir;
  `custodiet library remove P` deletes a fetched pin set from the user's library dir (never from this folder).
