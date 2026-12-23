# The override ledger

The owner may override any rule of this project except one: the override is recorded (ruling R035).
`tools/override_ledger.py` records what is overridden, when, why and by whom, and how it is put right, runs the
command, and records how it ended.

An override is never a pass. Its verdict is WAIVED, whatever the exit code, and no gate, release step or receipt reads
this ledger as evidence.

## Use

The ledger is `/var/lib/custodes-overrides/ledger.jsonl`. Everyone can read it and only root writes it, so the owner
types `sudo` in a terminal; the tool never calls it. COMMAND then runs as root too; one that belongs to another user
starts with `sudo -u NAME`. A copy that belongs to root is safer than the file in a checkout, which every
program of the user can change.

```sh
sudo python3 -I tools/override_ledger.py init --old-log FILE --by NAME          # once
sudo python3 -I tools/override_ledger.py run --what "skip the smoke lane" --why "a feature is needed first" \
     --by NAME --remedy "run the lane on the next commit" --due 2027-01-31 -- COMMAND
sudo python3 -I tools/override_ledger.py run --what TEXT --why TEXT --by NAME --no-remedy REASON -- COMMAND
sudo python3 -I tools/override_ledger.py amend --target HASH --by NAME --done "the lane passed on COMMIT"
python3 -I tools/override_ledger.py open       # overrides without an outcome, remedies, entries without a checkpoint
python3 -I tools/override_ledger.py head       # one line for the checkpoint file
python3 -I tools/override_ledger.py verify     # the chain, and against the checkpoints
```

## What it records

- Each use has two entries. The first is on the disk before the command starts; if it cannot be written, the command
  does not start. The second holds the exit code or signal, the times and the duration. A first entry without a second
  one is listed by `open`.
- A use needs a remedy with a due date, or a reason why none is relevant.
- A remedy that is done, a correction and a new due date are new entries that name the earlier entry by its hash.
  Nothing is edited or removed, not even a line that a crash cut short: the next use refuses and says how to go on.
- The tool has no option, variable or file that turns the record off. `-I` belongs to the command: without it, a
  variable or a file beside the tool can replace parts of Python. `--ledger` names another ledger for tests; root cannot
  use it to write.
- Everyone on the machine can read the texts and the command. A value in a common form of a password or key is
  refused; other forms are not noticed.

## How it is checked

Every entry holds its number, the hash of the entry before it and its own hash. `verify` finds an entry that was
edited, removed, inserted or moved. A chain that was computed again from the start is consistent in itself, and so is
one whose newest entries are gone. Only an earlier head that lies elsewhere shows these two.

`head` prints such a head: the number of the last entry, its hash and the time, and nothing that was typed, because
this repository is public. The line belongs in `docs/override_checkpoints.jsonl`, and the hash in an asset of each
release, not in the release notes, which stay editable. Both are done by hand: the tool commits nothing. An entry that
no checkpoint covers is reported as NOT CHECKPOINTED. The tool reads the file of this machine: a line counts there
before it is pushed, and only a pushed line protects.

## What it cannot do

It does not prevent, it shows.

- A user with root can bypass the tool, and can change or delete the ledger.
- An action that never went through it leaves no entry.
- What was written after the last checkpoint can be rewritten together with the whole chain.
- `--by` and the user behind `sudo` are not checked.
- The times are those of the machine. A clock that went back is refused or explained, a wrong clock is not noticed.
- Today the same person holds the machine and the repository with the checkpoints.
