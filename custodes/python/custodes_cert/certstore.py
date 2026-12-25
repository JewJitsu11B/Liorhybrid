"""Certificates stored as they are made (ruling R040, 22 December 2026).

What is accepted is written to the Alexandria store at once, under `accepted/`:

    accepted/certificates/<sha256>.json   a tool certificate, by its own digest (schema.digest)
    accepted/verdicts/<key>.json          its verdict, custodes.acceptedcert/1, with the Lean text that was checked;
                                          the key is the hash of what decided the verdict: api.reuse_inputs and the
                                          pins (record_key), so after a change of a pin the same certificate gets a
                                          second record beside the first
    accepted/modules/<key>.jsonl          a Lean module certificate, custodes.modulecert/1; the key is the sha256 of
                                          its content

Everything here is UNSIGNED and says so. No signing key is read. No gate, release or reuse path reads these folders:
they are apart from `checks/`, `lemmas/`, `decls/` and the receipts, which such paths do read. A stored record is evidence that a
check was made, not authority: whoever can write the file can write a consistent false one.

    python -m custodes_cert.certstore module MODULE... [--project DIR] [--source FILE] [--out DIR]
    python -m custodes_cert.certstore check FILE... [--project DIR] [--source FILE]
    python -m custodes_cert.certstore missing [--root DIR]... [--json]

`module` certifies a module that `lake build` has built: gates/g3_replay.py exports it with its closure and both
kernels check all of it (about a minute, several GB). It runs in a child process with an empty temporary store and no
signing key, so it reuses nothing, signs nothing and leaves the real store's bundles alone. The certificate holds one
line per declaration of the module with the key of declcert.compute_keys, which chains through every dependency.
`check` needs no Lean. `missing` names what was made and is not stored: modules by the content of their .olean files,
tool certificates by the Lean source of the check, theorem certificates (lemmacert) by the note that a failure to store
one leaves. A source left in .work/certs with no verdict is `unknown`: it shows that a check began, not how it ended.

A module certificate is about the declarations in its rows. The source is named by its hash: what its text means is
decided by the notations and macros of the project, and no program here reads a statement from it (lemmacert does, from
the .olean files).

A record's content is what was checked; `run` holds when and where. The same content twice is one record and the
first stays; different content under one key is refused. `record_sha256` is the hash of the whole record, `run`
included: it shows an edit, not a forger who computes it again. What can be derived is therefore derived again: the
hashes of the Lean text a tool record holds, and for a module the source and the .olean files that lake's build trace
names.

The Lean text is what was checked; the emitter only made it. Whether this checkout's emitter still gives the same
text is a state of its own (`examine`): a record of another emitter stands, is stored, and is named as such.

Exit codes: 0 done (check: holds; missing: nothing), 1 refused (check: does not hold; missing: something), 2 error."""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import api, certbatch, declcert, emit, lemmacert, run, schema, treehash
from .declcert import Name

TOOL_SCHEMA = "custodes.acceptedcert/1"
MODULE_SCHEMA = "custodes.modulecert/1"
NOTICE = "unsigned: not valid for release or reuse"
SUFFIX = ".modulecert.jsonl"
UNSTORED = ".unstored.json"
UNSTORED_CERT = ".unstored-cert.json"     # the certificate itself, when it came from no file that stays
NOT_STORED = "ACCEPTED BUT NOT STORED"      # commands that read a runner's answer pass on its lines with these words
KERNELS_NOTE = lemmacert.KERNELS_NOTE
MODULE_NAME = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*")
HEX = re.compile(r"[0-9a-f]{64}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")

Doc = dict[str, Any]


class StoreError(RuntimeError):
    """Nothing was stored, for the reason given."""


# ------------------------------------------------------------------ the store

def _git_top(where: Path) -> Path | None:
    try:
        r = subprocess.run(["git", "-C", str(where), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                           timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return Path(r.stdout.strip()).resolve() if r.returncode == 0 and r.stdout.strip() else None


def folder(store: Path | None = None) -> Path:
    """`accepted/` of the store. A store inside the checkout is refused, wherever in the repository it lies."""
    try:
        st = (store if store is not None else api.store_dir()).expanduser().resolve()
    except RuntimeError as e:
        raise StoreError(str(e)) from e
    for top in {api.root().resolve(), _git_top(api.root()) or api.root().resolve()}:
        if st.is_relative_to(top):
            raise StoreError(f"the Alexandria store {st} lies inside the checkout {top}; set CUSTODES_ALEXANDRIA to a "
                             "folder outside it")
    return st / "accepted"


def _sync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return              # a system that cannot open a folder
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_new(p: Path, data: bytes) -> None:
    with open(p, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def put(path: Path, data: bytes, same: Callable[[bytes], bool]) -> bool:
    """Create `path` with `data`, whole or not at all, and never replace a file. True if this call created it, False
    if the same content was there already. Different content under the name is refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        _write_new(tmp, data)
        try:
            os.link(tmp, path)
            _sync_dir(path.parent)
            return True
        except FileExistsError:
            pass
        except OSError as e:
            if e.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK):
                raise
            try:            # no hard links here: exclusive creation; a reader refuses a half-written record
                _write_new(path, data)
                _sync_dir(path.parent)
                return True
            except FileExistsError:
                pass
    finally:
        tmp.unlink(missing_ok=True)
    for wait in (0.0, 0.2, 0.5, 1.0):       # another writer may still be writing (only without hard links)
        time.sleep(wait)
        if same(path.read_bytes()):
            return False
    raise StoreError(f"different content under one key: {path} (sha256 {_sha(path.read_bytes())[:16]}) is kept; the "
                     f"new record (sha256 {_sha(data)[:16]}) is not stored")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _content(doc: Mapping[str, Any]) -> Doc:
    """A record without what describes the run and without its own hashes."""
    return {k: v for k, v in doc.items() if k not in ("run", "key", "record_sha256")}


sealed = lemmacert.sealed       # the record with the hash of everything else in it


def _seal_problems(doc: Mapping[str, Any]) -> list[str]:
    out = [] if doc.get("record_sha256") == sealed(doc)["record_sha256"] else \
        ["the record was edited: record_sha256 is not the hash of its content"]
    r: object = doc.get("run")
    if not schema.is_obj(r) or not UTC.fullmatch(str(r.get("at"))):
        out.append("no time of the run")
    return out


# ------------------------------------------------------------------ tool certificates

def check_inputs(cert: Doc, max_heartbeats: int | None = None) -> dict[str, str]:
    """api.reuse_inputs. The kernel root that `custodiet setup lean` made is not a git work tree, where that function
    cannot hash the library; its files are then hashed by name and content, as an input of another name."""
    try:
        return api.reuse_inputs(cert, max_heartbeats)
    except treehash.TreeHashError:
        lean = run.LEAN_DIR
        src, _ = emit.emit(cert, run.auto_band(cert), "auto", max_heartbeats)
        files = [[p.relative_to(lean).as_posix(), _sha(p.read_bytes())] for p in sorted(lean.rglob("*"))
                 if ".lake" not in p.relative_to(lean).parts and p.is_file()]
        out = {"cert_sha256": schema.digest(cert), "lean_sha256": _sha(src.encode()),
               "toolchain": (lean / "lean-toolchain").read_text().strip(),
               "manifest_sha256": _sha((lean / "lake-manifest.json").read_bytes()),
               "library_files": _sha(schema.canonical(files).encode())}
        if max_heartbeats is not None:
            out["max_heartbeats"] = str(max_heartbeats)
        return out


def pins_before() -> dict[str, str]:
    """The pins before a check, for store_tool. Never raises: pins that cannot be read are none, and store_tool then
    refuses the record."""
    try:
        return lemmacert.env_pins(run.LEAN_DIR)
    except Exception:  # noqa: BLE001 - a check must not end here; store_tool reads the pins again and says why
        return {}


def record_key(inputs: Mapping[str, str], pins: Mapping[str, str]) -> str:
    """The key of a verdict record: the hash of every input of the verdict, the pins among them. api.reuse_key over
    the inputs alone stays the key of the reuse records."""
    return api.reuse_key({**inputs, **{f"pin:{k}": v for k, v in pins.items()}})


def _text_problems(r: Doc, ins: Doc) -> list[str]:
    """Whether the Lean text a record holds is the one its hashes, its result and its certificate name."""
    src: object = r.get("lean_source")
    if not isinstance(src, str):
        return ["no Lean source"]
    res, sha = str(r.get("result")), str(r.get("certificate_sha256"))
    out: list[str] = []
    if _sha(src.encode()) != ins.get("lean_sha256"):
        out.append("the Lean source is not the one the inputs name")
    if _sha(_checked_source(src, res)) != r.get("lean_sha256"):
        out.append("lean_sha256 is not that of the recorded source and result")
    space, _, name = res.rpartition(".")
    if sha not in src or f"\nnamespace {space}\n" not in src or \
            not re.search(rf"^theorem {re.escape(name)}(?![\w.'])", src, re.M):
        out.append("the Lean source does not name this certificate and this result")
    return out


def _verdict_problems(rec: object) -> list[str]:
    """What is wrong with a verdict record taken by itself."""
    if not schema.is_obj(rec):
        return ["not an object"]
    r: Doc = rec
    if r.get("schema") != TOOL_SCHEMA:
        return [f"schema {r.get('schema')!r}, not {TOOL_SCHEMA}"]
    out: list[str] = []
    ins: object = r.get("inputs")
    if not schema.is_obj(ins) or not all(isinstance(v, str) for v in ins.values()):
        return ["no inputs"]
    if r.get("verdict") != "ACCEPT":
        out.append(f"verdict {r.get('verdict')!r}: only ACCEPT is a certificate")
    if r.get("signed") is not False or r.get("notice") != NOTICE:
        out.append("the record does not say that it is unsigned")
    if ins.get("cert_sha256") != r.get("certificate_sha256"):
        out.append("the inputs name another certificate")
    ax: object = r.get("axioms")
    if not schema.is_list(ax) or not {str(a) for a in ax} <= run.ALLOWED:
        out.append("axioms missing or not permitted")
    if not HEX.fullmatch(str(r.get("lean_sha256"))):
        out.append("no lean_sha256")
    if r.get("toolchain") != ins.get("toolchain"):
        out.append("the toolchain is not that of the inputs")
    pins: object = r.get("pins")
    if not schema.is_obj(pins) or pins.get("toolchain") != ins.get("toolchain") or \
            not {"mathlib", *(f"bin.{b}" for b in lemmacert.PINNED_BINARIES)} <= pins.keys():
        out.append("the pins are incomplete or of another toolchain")
    elif record_key({str(k): str(v) for k, v in ins.items()}, {str(k): str(v) for k, v in pins.items()}) != r.get("key"):
        out.append("the key is not the hash of the recorded inputs and pins")
    return out + _text_problems(r, ins) + _seal_problems(r)


def _checked_source(src: str, result: str) -> bytes:
    """What run.run_cert gives to Lean for an emitted source."""
    return f"{src}\n#print axioms {result}\n".encode()


SAME, OTHER, NONE = "same emitter", "another emitter", "no emitter"
EMITTER = {OTHER: "this checkout's emitter gives another Lean text for the certificate; the record holds the text that "
                  "was checked, and stands",
           NONE: "this checkout's emitter gives no Lean text for the certificate; the record holds the text that was "
                 "checked, and stands"}


def _emitted(rec: Doc, cert: Doc) -> tuple[list[str], str]:
    """(problems, state): the recorded text against the one this checkout's emitter gives. Another text is a state,
    not a problem; with the same text the result must be the same too. No Lean runs."""
    hb = rec["inputs"].get("max_heartbeats")
    try:
        src, res = emit.emit(cert, run.auto_band(cert), "auto", int(hb) if hb is not None else None)
    except Exception:  # noqa: BLE001 - a spec this checkout no longer emits says nothing about what was checked
        return [], NONE
    if src != rec.get("lean_source"):
        return [], OTHER
    return ([] if res == rec.get("result") else [f"the result is not {res}"]), SAME


def examine(path: Path, files: tuple[bytes, bytes] | None = None) -> tuple[list[str], str]:
    """(problems, emitter state) of a stored verdict record and the certificate it names, read again from both files,
    or of the given bytes of both, so that a finding kept for later is about those bytes and no others.
    `check` and `missing` both decide by this. The state is SAME, OTHER or NONE, and "" for a record with problems.
    Never raises, for the reason module_problems gives."""
    try:
        problems, state = _examine(path, files)
        return problems, "" if problems else state
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError) as e:
        return [f"malformed: {type(e).__name__}: {e}"], ""


def check_verdict(path: Path) -> list[str]:
    """The problems alone."""
    return examine(path)[0]


def _examine(path: Path, files: tuple[bytes, bytes] | None) -> tuple[list[str], str]:
    try:
        rec: Any = lemmacert.parsed(files[0].decode("utf-8") if files else path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"unreadable: {type(e).__name__}: {e}"], ""
    out, state = _verdict_problems(rec), ""
    if not schema.is_obj(rec):
        return out, state
    if rec.get("key") != path.stem:
        out.append("filed under another key")
    sha = str(rec.get("certificate_sha256"))
    cp = path.parent.parent / "certificates" / f"{sha}.json"
    try:
        c = schema.checked(lemmacert.parsed(files[1].decode("utf-8") if files else cp.read_text(encoding="utf-8")))
        if c["sha256"] != sha:
            out.append(f"the certificate {cp.name} holds another certificate")
        if c["spec_id"] != rec.get("spec_id"):
            out.append("the certificate is of another spec")
        if schema.is_obj(rec.get("inputs")):
            more, state = _emitted(rec, c)
            out += more
    except (OSError, ValueError) as e:
        out.append(f"certificate {cp.name}: {type(e).__name__}: {e}")
    return out, state


def store_tool(cert: object, verdict: Mapping[str, Any], before: Mapping[str, str], max_heartbeats: int | None = None,
               store: Path | None = None, pins: Mapping[str, str] | None = None) -> Path:
    """Store an accepted certificate, then its verdict; the path of the verdict. `before` and `pins`: check_inputs and
    pins_before as they were before the check. Refused for any other verdict, and when an input or a pin changed while
    the check ran."""
    if verdict.get("verdict") != "ACCEPT":
        raise StoreError(f"verdict {verdict.get('verdict')!r}: only ACCEPT is stored")
    try:
        c = schema.checked(cert)
        after = check_inputs(c, max_heartbeats)
        src, res = emit.emit(c, run.auto_band(c), "auto", max_heartbeats)
    except (ValueError, KeyError, TypeError) as e:
        raise StoreError(f"not a certificate: {e}") from e
    now = lemmacert.env_pins(run.LEAN_DIR)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    changed += [f"pin {k}" for k in sorted(now) if pins is not None and pins.get(k) != now[k]]
    if changed:
        raise StoreError(f"changed while the check ran: {', '.join(changed)}")
    if verdict.get("lean_sha256") != _sha(_checked_source(src, res)):
        raise StoreError("the verdict is about another Lean source than the one this certificate gives")
    key = record_key(after, now)
    prov: object = verdict.get("provenance")
    rec: Doc = {"schema": TOOL_SCHEMA, "signed": False, "notice": NOTICE, "verdict": "ACCEPT",
                "certificate_sha256": c["sha256"], "spec_id": c["spec_id"], "result": verdict.get("result"),
                "lean_sha256": verdict["lean_sha256"], "axioms": sorted(str(a) for a in verdict.get("axioms", ["?"])),
                "toolchain": after["toolchain"], "pins": now, "inputs": after, "lean_source": src, "key": key,
                "run": {"at": _now(), "host": socket.gethostname(), "engine": verdict.get("engine"),
                        "band_rows": verdict.get("band_rows"), "provenance": prov}}
    rec = sealed(rec)
    problems = _verdict_problems(rec)
    if problems:
        raise StoreError("; ".join(problems))
    d = folder(store)
    envelope = {k: c[k] for k in api.ENVELOPE}

    def same_cert(old: bytes) -> bool:
        return old == cert_bytes

    def same_verdict(old: bytes) -> bool:
        try:
            o: object = lemmacert.parsed(old)
        except ValueError:
            return False
        return schema.is_obj(o) and _content(o) == _content(rec) and _verdict_problems(o) == []

    cert_bytes = (schema.canonical(envelope) + "\n").encode()
    put(d / "certificates" / f"{c['sha256']}.json", cert_bytes, same_cert)
    vp = d / "verdicts" / f"{key}.json"
    put(vp, (json.dumps(rec, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode(), same_verdict)
    return vp


def _note(verdict: Mapping[str, Any], end: str = UNSTORED) -> Path:
    return run.WORK / f"{str(verdict.get('cert_sha256'))[:16]}{end}"


def _same_cert(path: Path, cert: object) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")) == cert)
    except (OSError, ValueError):
        return False


def not_stored(cert: object, verdict: Mapping[str, Any], error: Exception | str, path: Path | None, who: str) -> str:
    """An accepted certificate was not stored: one plain line on stderr, and a note beside the emitted source so that
    `missing` and the hooks name it with the command that stores it. A certificate that came from no file, or from the
    temporary folder where `custodiet cert check` hands it over, is kept beside the note for that command. Never
    raises; the reason, as text."""
    why = str(error) if isinstance(error, (str, StoreError)) else f"{type(error).__name__}: {error}"
    note = _note(verdict)
    failed = ""
    try:
        if path is None or not _same_cert(path, cert) or \
                path.resolve().parent == Path(tempfile.gettempdir()).resolve() / "custodes-certs":
            path = _note(verdict, UNSTORED_CERT)
            path.write_text(json.dumps(cert, ensure_ascii=False), encoding="utf-8")
        note.write_text(json.dumps({"lean_sha256": verdict.get("lean_sha256"), "reason": why, "at": _now(),
                                    "certificate": str(path), "command": tool_command(path)}), encoding="utf-8")
    except (OSError, TypeError, ValueError) as e:
        failed = f"{who}: the note {note} could not be written either: {e}"
    again = f"run: {tool_command(path)}" if path is not None else "check it again"
    print(f"{who}: {NOT_STORED}: {why}. To store it, repair the cause and {again}", file=sys.stderr)
    if failed:
        print(failed, file=sys.stderr)
    return why


def now_stored(verdict: Mapping[str, Any]) -> None:
    """Remove the note of an earlier failure."""
    for end in (UNSTORED, UNSTORED_CERT):
        try:
            _note(verdict, end).unlink(missing_ok=True)
        except OSError:
            pass


def _theorem_note(command: str) -> Path:
    return run.WORK / f"theorem-{_sha(command.encode())[:16]}{UNSTORED}"


def theorem_not_stored(decl: str, key: str, error: str, command: str) -> None:
    """not_stored for a theorem certificate (lemmacert.certify). `command` makes and stores it; it names the note too, so
    that a later run of it, whatever it ends in, leaves one note at most. Never raises."""
    print(f"custodes_cert.lemmacert: {NOT_STORED}: {error}. To store it, repair the cause and run: {command}",
          file=sys.stderr)
    note = _theorem_note(command)
    try:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps({"theorem": decl, "reuse_key": key, "reason": error, "at": _now(), "command": command}),
                        encoding="utf-8")
    except (OSError, ValueError) as e:
        print(f"custodes_cert.lemmacert: the note {note} could not be written either: {e}", file=sys.stderr)


def theorem_stored(command: str) -> None:
    """Remove the note of an earlier failure."""
    try:
        _theorem_note(command).unlink(missing_ok=True)
    except OSError:
        pass


class Pending:
    """One certificate from the command line: its inputs read before the check, the record written after it. Nothing
    here changes a verdict or raises: a failure is one plain line on stderr, and a note beside the emitted source so
    that `missing` names it."""

    def __init__(self, cert: object, path: Path, max_heartbeats: int | None = None) -> None:
        self.cert, self.path, self.hb = cert, path, max_heartbeats
        self.before: dict[str, str] = {}
        self.pins = pins_before()
        self.error = ""
        try:
            if schema.is_obj(cert):
                self.before = check_inputs(cert, max_heartbeats)
        except Exception as e:  # noqa: BLE001 - reported by finish, and only if the kernel accepts
            self.error = f"the inputs could not be read before the check: {type(e).__name__}: {e}"

    def finish(self, verdict: Mapping[str, Any]) -> Path | None:
        if verdict.get("verdict") != "ACCEPT":
            return None
        try:
            if self.error:
                raise StoreError(self.error)
            p = store_tool(self.cert, verdict, self.before, self.hb, pins=self.pins)
        except Exception as e:  # noqa: BLE001 - the verdict stands whatever the store does
            not_stored(self.cert, verdict, e, self.path, "custodes_cert.run")
            return None
        print(f"custodes_cert.run: stored ({NOTICE}): {p}", file=sys.stderr)
        now_stored(verdict)
        return p


# ------------------------------------------------------------------ Lean modules: sources and .olean files

def _packages(project: Path) -> tuple[dict[str, str], list[Path]]:
    """name -> revision ("path" for a package given by a path), and the folders of the packages given by a path; not those in
    the .lake/packages of another project (physcheck takes Mathlib from there), which are not sources of this one."""
    m: object = json.loads((project / "lake-manifest.json").read_text(encoding="utf-8"))
    pk: object = m.get("packages", []) if schema.is_obj(m) else []
    revs: dict[str, str] = {}
    dirs: list[Path] = []
    for p in pk if schema.is_list(pk) else []:
        if not schema.is_obj(p):
            continue
        revs[str(p.get("name"))] = str(p.get("rev") or "path")
        d = Path(str(p.get("dir")))
        if p.get("type") == "path" and (".lake", "packages") not in zip(d.parts, d.parts[1:]):
            dirs.append((project / d).resolve())
    return revs, dirs


def _source_roots(package: Path) -> list[Path]:
    out = [package]
    for name in ("lakefile.toml", "lakefile.lean"):
        f = package / name
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="replace")
            out += [(package / m).resolve() for m in re.findall(r'srcDir\s*:?=\s*"([^"]+)"', text)]
    return out


def olean_file(package: Path, module: str) -> Path:
    return package / ".lake" / "build" / "lib" / "lean" / (module.replace(".", "/") + ".olean")


def olean_sha(olean: Path) -> str:
    """One hash over every part of a built module (.olean, .olean.server, .olean.private)."""
    parts = [p for p in olean.parent.glob(olean.name + "*") if p.suffix != ".hash" and p.is_file()]
    return _sha(schema.canonical([[p.name[len(olean.stem):], _sha(p.read_bytes())] for p in sorted(parts)]).encode())


def loaded(module: str, path: Iterable[str]) -> str:
    """olean_sha of the file that Lean loads for a module, "" for none: it takes the first folder of its path that has
    the first part of the name (Lean.SearchPath.findWithExt), and those of the packages come before the project's."""
    top, rel = module.split(".")[0], module.replace(".", "/") + ".olean"
    first = next((d for d in map(Path, path) if (d / top).is_dir() or (d / f"{top}.olean").exists()), None)
    return "" if first is None else olean_sha(first / rel)


def lake_hash(b: bytes) -> str:
    """Lake's hash of a file as its build traces hold it (Lake.computeBinFileHash: Lean's hash of the bytes, which is
    MurmurHash64A with seed 11, mixed into Hash.nil). It says which file lake read or left; it does not resist a
    forger, and the certificate records sha256 as well."""
    m, mask = 0xC6A4A7935BD1E995, (1 << 64) - 1
    h = (11 ^ (len(b) * m)) & mask
    whole = len(b) // 8 * 8
    for (k,) in struct.iter_unpack("<Q", b[:whole]):
        k = k * m & mask
        h = (h ^ ((k ^ (k >> 47)) * m & mask)) * m & mask
    if len(b) > whole:
        h = (h ^ int.from_bytes(b[whole:], "little")) * m & mask
    h = (h ^ (h >> 47)) * m & mask
    k = (h ^ (h >> 47)) * m & mask
    return f"{((1723 ^ k ^ (k >> 47) ^ m) * m) & mask:016x}"


def lake_text_hash(data: bytes) -> str:
    """The same of a text file (Lake.computeTextFileHash): line ends as LF."""
    return lake_hash(data.replace(b"\r\n", b"\n"))


def built_from(package: Path, module: str) -> tuple[Path, str]:
    """The source file a built module was made from, and lake's hash of its text, both from the trace that
    `lake build` writes beside the .olean file. Refused unless every part of the module is the file that this build
    left: the kernels read the .olean file, and nothing but the trace ties it to the source. Lake does not compare
    them: it takes the hash of an output from the .hash file beside it (Lake.fetchFileHash)."""
    o = olean_file(package, module)
    t = o.with_suffix(".trace")
    rel = "/" + module.replace(".", "/") + ".lean"
    try:
        doc: object = json.loads(t.read_text(encoding="utf-8"))
        parts = [p for p in (o, Path(f"{o}.server"), Path(f"{o}.private")) if p.is_file()]
        here = sorted(lake_hash(p.read_bytes()) + p.name[len(o.stem):] for p in parts)
    except (OSError, ValueError) as e:
        raise StoreError(f"{module}: no readable build trace {t} ({type(e).__name__}), so nothing shows which source "
                         f"was built; run: lake build +{module}") from e
    left: object = doc.get("outputs") if schema.is_obj(doc) else None
    named: object = left.get("o") if schema.is_obj(left) else None
    if not schema.is_list(named) or sorted(str(x) for x in named) != here:
        raise StoreError(f"{module}: {o} is not what the build in its trace left, so nothing shows which source it was made "
                         f"from; delete it and build it again: lake build +{module}")
    inputs: object = doc.get("inputs") if schema.is_obj(doc) else None
    found = [(Path(str(x[0])), str(x[1])) for x in (inputs if schema.is_list(inputs) else [])
             if schema.is_list(x) and len(x) == 2 and isinstance(x[1], str) and ("/" + str(x[0])).endswith(rel)]
    if len(found) != 1:
        raise StoreError(f"{module}: the build trace {t} names {len(found)} source files, not one")
    return found[0]


def find_source(package: Path, module: str, source: Path | None = None) -> Path:
    """The file that holds the text the module was built from: `source` if given, else the first of the package's
    source folders and the trace's own path that does. A file with any other text is refused."""
    there, want = built_from(package, module)
    rel = module.replace(".", "/") + ".lean"
    tried = [source] if source is not None else [*(r / rel for r in _source_roots(package)), there]
    tried = [p for p in tried if p.is_file()]
    for p in tried:
        if lake_text_hash(p.read_bytes()) == want:
            return p
    raise StoreError(f"{module}: {tried[0] if tried else 'no source file found'} is not the text the module was built "
                     f"from (its build trace names {there}); build it again: lake build +{module}")


def without_init(text: str) -> bool:
    """Whether a source begins with `prelude`: then it does not import Init, and `=`, Nat or propext can be its own."""
    first = [w for _, (_, w) in zip(range(2), certbatch.header_tokens(text))]
    return first[:1] == ["prelude"] or first == ["module", "prelude"]


def local_modules(project: Path, module: str, source: Path | None = None) -> dict[str, dict[str, str]]:
    """The module and every module of this project (and of packages given by a path) that it imports, transitively:
    source path from the project, sha256 of the source, and hash of the .olean files. Every source must be the text
    that lake built (find_source)."""
    packages = [project, *_packages(project)[1]]
    out: dict[str, dict[str, str]] = {}
    todo = [module]
    while todo:
        m = todo.pop()
        if m in out:
            continue
        for pkg in packages:
            if olean_file(pkg, m).is_file():
                src = find_source(pkg, m, source if m == module else None)
                out[m] = {"path": Path(os.path.relpath(src, project)).as_posix(), "sha256": _sha(src.read_bytes()),
                          "olean_sha256": olean_sha(olean_file(pkg, m))}
                imports = certbatch.imports_of(src)
                if certbatch.UNREAD in imports:
                    raise StoreError(f"an import of {src} cannot be read")
                todo += imports
                break
            if m == module:
                raise StoreError(f"{m}: no .olean file in {project}; build it: lake build +{m}")
    return out


_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'\n])'")
_RAW = re.compile(r'r(#*)"')
_NAME = r"((?:«[^»\n]*»|[^\s:({\[⦃«])+)"
# a command on the line of an unnamed `section` or `end` is not its label
_LABEL = rf"(?:[ \t]+(?!(?:@|(?:theorem|lemma|def|abbrev|instance|example|namespace|section|mutual|end|open|variable|universe|" \
         rf"private|protected|noncomputable|public|local|attribute|set_option|structure|inductive|class)\b)){_NAME})?"
_SCOPE = re.compile(rf"(?<![\w.«'`])(?:(theorem|lemma|namespace)\s+{_NAME}|(section|mutual|end)(?![\w'.!?]){_LABEL})")
_PRIVATE = re.compile(r"_private\.(?:.*?\.)?\d+\.")


def shown(name: Iterable[str | int]) -> str:
    """A declaration's name as text, with « » around a part that is not one word. Without them the one part of `«A.b»` reads
    like the two of `A.b`, and a theorem named `«1 = 2»` like a statement."""
    return ".".join(str(x) if isinstance(x, int) or re.fullmatch(r"[^\W\d][\w'!?]*", x) else f"«{x}»" for x in name)


def _parts(name: str) -> list[str]:
    """The parts of a name as a source writes it."""
    return [quoted or word for quoted, word in re.findall(r"«([^»]*)»|([^.«»]+)", name)]


def code_text(text: str) -> str:
    """Lean source without comments (block comments nest) and without the content of strings."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        word = i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_'")
        if text.startswith("--", i):
            i = text.find("\n", i)
            i = n if i < 0 else i
        elif text.startswith("/-", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            out.append(" ")
        elif text[i] == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            out.append('""')
        elif not word and (m := _RAW.match(text, i)):
            end = text.find('"' + m.group(1), m.end())
            i = n if end < 0 else end + 1 + len(m.group(1))
            out.append('""')
        elif not word and (m := _CHAR.match(text, i)):
            i = m.end()
            out.append(" ")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def theorem_names(text: str) -> list[str]:
    """The full names, as `shown` writes them, of what `theorem` and `lemma` declare in a source: with the namespaces open
    there. What a macro declares is not seen."""
    out: list[str] = []
    open_: list[str] = []           # one entry per name component; "" for a section or a mutual block
    for word, name, block, label in _SCOPE.findall(code_text(text)):
        own = _parts(str(name))
        parts = len(_parts(str(label))) or 1                # without a name: one
        if word == "namespace":
            open_ += own
        elif block == "end":
            del open_[max(0, len(open_) - parts):]
        elif block:
            open_ += [""] * (parts if block == "section" else 1)
        elif own and not own[0].startswith("$"):
            out.append(shown(own[1:] if own[0] == "_root_" else [*(x for x in open_ if x), *own]))
    return out


def unmatched(text: str, theorems: Iterable[str]) -> list[str]:
    """Theorems the source declares and `theorems` does not hold, both by full name. The name Lean gives a private
    theorem is compared without its prefix. A name that the source declares twice has to be held twice: beside a private
    theorem of that name, a second one can fail without failing the build (`#guard_msgs (drop error) in`)."""
    held = Counter(_PRIVATE.sub("", t, count=1) if t.startswith("_private.") else t for t in theorems)
    return sorted((Counter(theorem_names(text)) - held).elements())


# ------------------------------------------------------------------ module certificates

def rows_of(facts: Mapping[Name, declcert.Facts], keys: Mapping[Name, str],
            roots: Iterable[Name]) -> tuple[list[Doc], list[str]]:
    """One row per declaration of every key node that holds a root (the module's own declarations), and the keys
    those nodes depend on outside themselves: the imported ones. The fields are those of a declcert bundle line."""
    mine = {keys[r] for r in roots}
    nodes: dict[str, list[Name]] = {}
    for n, k in keys.items():
        if k in mine:
            nodes.setdefault(k, []).append(n)
    rows: list[Doc] = []
    outside: set[str] = set()
    for k, ms in nodes.items():
        deps = sorted({keys[d] for m in ms for d in facts[m].deps} - {k})
        outside |= set(deps) - mine
        rows += [{"name": list(m), "kind": facts[m].kind, "type_hash": facts[m].type_hash,
                  "value_hash": facts[m].value_hash, "deps": deps, "key": k} for m in ms]
    rows.sort(key=lambda r: (declcert.dotted(tuple(r["name"])), json.dumps(r["name"])))
    return rows, sorted(outside)


def content_key(header: Mapping[str, Any], rows: list[Doc]) -> str:
    return _sha(schema.canonical([_content(header), rows]).encode())


def encode(header: Mapping[str, Any], rows: list[Doc]) -> bytes:
    return "".join(schema.canonical(x) + "\n" for x in [header, *rows]).encode()


def read_module(data: bytes) -> tuple[Doc, list[Doc]]:
    """Header and rows of a module certificate; ValueError if it is not one."""
    lines: list[object] = [lemmacert.parsed(x) for x in data.decode("utf-8").splitlines() if x.strip()]
    if not lines or not all(schema.is_obj(x) for x in lines):
        raise ValueError("not JSON lines of objects")
    docs: list[Doc] = [x for x in lines if schema.is_obj(x)]
    if docs[0].get("schema") != MODULE_SCHEMA:
        raise ValueError(f"schema {docs[0].get('schema')!r}, not {MODULE_SCHEMA}")
    return docs[0], docs[1:]


def _row_problems(h: Doc, rows: list[Doc]) -> list[str]:
    out: list[str] = []
    pins: Any = h.get("pins")
    if not schema.is_obj(pins) or any(p not in pins for p in declcert.PIN_NAMES):
        return ["no pins"]
    if h.get("declarations") != len(rows) or not rows:
        out.append(f"the header counts {h.get('declarations')} declarations, the file has {len(rows)}")
    names: list[str] = []
    nodes: dict[str, list[Doc]] = {}
    for r in rows:
        nm: object = r.get("name")
        if not schema.is_list(nm) or not nm or not schema.is_list(r.get("deps")):
            return [*out, "a row has no name or no dependency list"]
        names.append(json.dumps(nm, ensure_ascii=False))
        nodes.setdefault(str(r.get("key")), []).append(r)
    out += [f"{n} is listed twice" for n in sorted({n for n in names if names.count(n) > 1})] \
        if len(set(names)) != len(names) else []
    imported = {str(k) for k in h.get("imported", [])}
    used: set[str] = set()
    for k, rs in nodes.items():
        first = declcert.dotted(tuple(rs[0]["name"]))
        deps = [str(d) for d in rs[0]["deps"]]
        if any(r["deps"] != rs[0]["deps"] for r in rs):
            out.append(f"{first}: the declarations of one key differ in their dependencies")
        want = declcert.node_key([(tuple(r["name"]), str(r.get("kind")), str(r.get("type_hash")),
                                   str(r.get("value_hash"))) for r in rs], str(h.get("toolchain")),
                                 {str(a): str(b) for a, b in pins.items()}, deps)
        if want != k:
            out.append(f"{first}: its key does not follow from its name, kind, statement, value, dependencies, "
                       "toolchain and pins")
        lost = [d for d in deps if d not in nodes and d not in imported]
        if lost:
            out.append(f"{first}: dependency {lost[0][:16]} is neither a row nor an imported key")
        used |= set(deps)
    if imported != used - nodes.keys():
        out.append("the imported keys are not those the rows depend on")
    thms = sorted(shown(r["name"]) for r in rows if r.get("kind") == "thm")
    if h.get("theorems") != thms:
        out.append("the theorems listed in the header are not those of the rows")
    return out


def module_problems(h: Doc, rows: list[Doc]) -> list[str]:
    """What a module certificate shows to be wrong by itself, with nothing else read. Never raises: one bad file in the
    store must not stop the list of what is missing."""
    try:
        return _module_problems(h, rows)
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError) as e:
        return [f"malformed: {type(e).__name__}: {e}"]


def _module_problems(h: Doc, rows: list[Doc]) -> list[str]:
    out = _row_problems(h, rows) + _seal_problems(h)
    if h.get("key") != content_key(h, rows):
        out.append("the key is not the hash of the content")
    if h.get("signed") is not False or h.get("notice") != NOTICE:
        out.append("the certificate does not say that it is unsigned")
    if h.get("leanchecker") != "PASS" or h.get("nanoda") != "PASS":
        out.append("both kernels' PASS is required")
    ax: object = h.get("axioms")
    if not schema.is_list(ax) or not {str(a) for a in ax} <= run.ALLOWED:
        out.append("axioms missing or not permitted")
    mine_too = [declcert.dotted(tuple(r["name"])) for r in rows if r.get("kind") == "axiom"]
    if mine_too:            # the permitted ones are the toolchain's
        out.append(f"the module declares an axiom: {mine_too[0]}")
    src: object = h.get("sources")
    mine: object = src.get(h.get("module")) if schema.is_obj(src) else None
    if not schema.is_obj(mine) or mine.get("sha256") != h.get("source_sha256"):
        out.append("source_sha256 is not that of the module in `sources`")
    if not schema.is_obj(src) or not all(schema.is_obj(s) and all(isinstance(s.get(k), str) for k in (
            "path", "sha256", "olean_sha256")) for s in src.values()):
        out.append("a source has no path or no hash")
    if not HEX.fullmatch(str(h.get("closure_sha256"))):
        out.append("no closure_sha256")
    return out


def _find_project(h: Doc, path: Path) -> Path | None:
    for base in (_git_top(path.resolve().parent), _git_top(Path.cwd()), _git_top(api.root())):
        if base is not None and (base / str(h.get("project")) / "lean-toolchain").is_file():
            return (base / str(h.get("project"))).resolve()
    return None


def environment_problems(h: Doc, project: Path, source: Path | None = None) -> list[str]:
    """Where a module certificate no longer fits the sources, packages, toolchain and pins as they are now."""
    out: list[str] = []
    tc = (project / "lean-toolchain").read_text(encoding="utf-8").strip()
    if tc != h.get("toolchain"):
        out.append(f"toolchain {h.get('toolchain')}, the project has {tc}")
    f = api.root() / "gates" / "replay" / "binaries.toml"
    table: Any = api.toml_loads(f.read_text(encoding="utf-8")).get(tc) if f.is_file() else None
    if not schema.is_obj(table):
        out.append(f"this checkout pins no binaries for {tc}, so the pins cannot be compared")
    else:
        out += [f"pin of {p} differs from this checkout's" for p in declcert.PIN_NAMES
                if table.get(p) != h["pins"].get(p)]
    if _packages(project)[0] != h.get("packages"):
        out.append("the packages of lake-manifest.json changed")
    for m, rec in sorted(h["sources"].items()):
        p = source if source is not None and m == h.get("module") else project / str(rec.get("path"))
        if not p.is_file():
            out.append(f"source of {m} not found: {p}")
        elif _sha(p.read_bytes()) != rec.get("sha256"):
            out.append(f"source of {m} changed: {p}")
        elif m == h.get("module"):
            text = p.read_text(encoding="utf-8", errors="replace")
            lost = [n for n in unmatched(text, h["theorems"]) if n not in h.get("text_unmatched", [])]
            if lost:
                out.append(f"theorems of the source are not in the certificate: {', '.join(lost[:5])}")
    return out


def check_module(path: Path, project: Path | None = None, source: Path | None = None) -> list[str]:
    """Every reason a module certificate does not hold now; no Lean runs."""
    try:
        h, rows = read_module(path.read_bytes())
    except (OSError, ValueError) as e:
        return [f"unreadable: {type(e).__name__}: {e}"]
    out = module_problems(h, rows)
    if HEX.fullmatch(path.stem) and path.stem != h.get("key"):
        out.append("filed under another key")
    if out:
        return out
    proj = project if project is not None else _find_project(h, path)
    if proj is None:
        return [f"the Lean project {h.get('project')!r} was not found; name it with --project"]
    try:
        return environment_problems(h, proj.resolve(), source)
    except (OSError, ValueError) as e:
        return [f"the project {proj} cannot be read: {type(e).__name__}: {e}"]


def refuse_other_imports(project: Path, sources: dict[str, dict[str, str]]) -> None:
    """Every module of the project that goes into the certificate must have been built on the imports its source names. Code of
    the project that runs during a build can put a module on others: on one with a `propext` that says False, say, and without
    Lean's own Init. The certificate would list that axiom as a permitted one, and would not name its source."""
    sys.path.insert(0, str(api.root()))
    from gates import g3_replay as g3
    packages = [project, *_packages(project)[1]]
    for m, s in sources.items():
        o, src = next(f for g in packages if (f := olean_file(g, m)).is_file()), project / s["path"]
        text = src.read_text(encoding="utf-8", errors="replace")
        named = {*certbatch.imports_of(src), *(() if without_init(text) else ("Init",))}
        built = g3.olean_imports(o, s["olean_sha256"])
        if built is None or set(built) != named:
            raise StoreError(f"{m} was built on {sorted(set(built or ()))}, and its source names {sorted(named)}: code that ran "
                             "during the build changed it")


def _replay(project: Path, module: str, work: Path) -> Doc:
    """In the child process: export, both kernels, cross-check and the .olean replay, all by gates/g3_replay.py."""
    sys.path.insert(0, str(api.root()))
    from gates import g3_replay as g3
    from gates.common import GateError, Report, run as grun
    rep = Report("CERTSTORE")
    label = f"module {module}"
    out: Doc = {"rows": [], "imported": []}
    ud = work / "unit"
    ud.mkdir()
    exp, roots, dg, path = ud / "x.ndjson", ud / "x.roots", ud / "x.digest", ""
    t0 = time.monotonic()
    try:
        r = grun(["lake", "build", "--no-build", f"+{module}"], project, 1800)     # +: the module, not a package of that name
        if r.returncode != 0:
            raise GateError(f"{module} is not built from its current source; first run: lake build +{module}")
        if g3.check_pins(project, g3.PINS, rep):
            path = g3.lean_path(project, None)
            lemmacert.refuse_doubles(project, path, g3.tool(project, "lean"))
            g3.export_modules(project, [module], None, exp, roots)
            g3.olean_digests(project, [module], None, dg, work)
            g3.check_export(label, exp, roots, rep, ud, None, project, time.monotonic() - t0, dg, "modulecert",
                            f"modulecert-{uuid.uuid4().hex}")
            if not rep.findings:
                g3.check_olean(label, project, [module], None, False, rep, ud)
        if not rep.findings and not rep.reused:
            read = ud / "kernel-export.ndjson"      # the private copy both kernels read
            axioms = g3.scan_export(read)["axioms"]
            for x in lemmacert.imitated(axioms):
                rep.fail(f"{label}: rejects the axiom {x}, which is only written like a permitted one")
            facts = g3.declcert_facts(read)
            tc = (project / "lean-toolchain").read_text(encoding="utf-8").strip()
            pins = {p: g3._pins(tc)[p] for p in declcert.PIN_NAMES}  # pyright: ignore[reportPrivateUsage]
            keys = declcert.compute_keys(facts, tc, pins)
            own: list[Name] = [tuple(json.loads(x)) for x in roots.read_text().splitlines() if x.strip()]
            rows, imported = rows_of(facts, keys, own)
            skipped = Path(f"{roots}.skipped").read_text().splitlines()
            out |= {"rows": rows, "imported": imported, "toolchain": tc, "pins": pins, "closure_declarations": len(facts),
                    "closure_sha256": g3._sha256_file(read),  # pyright: ignore[reportPrivateUsage]
                    "axioms": sorted(declcert.dotted(a) for a in axioms),
                    "lean_path": [str(project / d) for d in path.split(":") if d],
                    "skipped": [shown(json.loads(x)) for x in skipped if x.strip()]}
    except (GateError, declcert.DeclCertError, OSError, KeyError, ValueError) as e:
        rep.fail(f"{label}: {type(e).__name__}: {e}")
    return out | {"findings": rep.findings, "notes": rep.notes, "reused": rep.reused}


def child_env(work: Path) -> dict[str, str]:
    """The child's environment: a store and receipts of its own, no signing key, no ledger, nothing reused."""
    return {**os.environ, "CUSTODES_ALEXANDRIA": str(work / "store"), "CUSTODES_RECEIPT_STORE": str(work / "receipts"),
            "CUSTODES_SIGNING_KEY": str(work / "no-key"), "CUSTODES_RECEIPT_WRITE": "0", "CUSTODES_DECLLEDGER": "off",
            "CUSTODES_COLD": "1", "CUSTODES_ROOT": str(api.root()), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(x for x in (str(Path(__file__).resolve().parents[1]),
                                                      os.environ.get("PYTHONPATH", "")) if x)}


def replay(project: Path, module: str) -> Doc:
    """_replay in a child process; its answer, or one that carries a finding."""
    with tempfile.TemporaryDirectory(prefix="certstore-") as tds:
        work = Path(tds)
        ans = work / "answer.json"
        r = subprocess.run([sys.executable, "-m", "custodes_cert.certstore", "_replay", module, "--project",
                            str(project), "--work", str(work)], env=child_env(work), capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        try:
            got: object = json.loads(ans.read_text(encoding="utf-8")) if r.returncode == 0 else None
        except (OSError, ValueError):
            got = None
        if schema.is_obj(got):
            return got
        return {"findings": [f"the replay did not finish (exit {r.returncode}): {(r.stderr or r.stdout)[-600:]}"]}


def certify_module(module: str, project: Path, source: Path | None = None, out: Path | None = None,
                   store: Path | None = None, checker: Callable[[Path, str], Doc] = replay) -> Doc:
    """Check a built module in both kernels and store its certificate; with `out`, also there as
    <module>.modulecert.jsonl. {"verdict": ACCEPT | REJECT | ERROR, ...}; nothing is stored unless ACCEPT."""
    if not MODULE_NAME.fullmatch(module):
        return {"verdict": "ERROR", "module": module, "reasons": ["not a module name"]}
    project = project.expanduser().resolve()
    try:
        d = folder(store)
        before = local_modules(project, module, source)
        text = (source or project / before[module]["path"]).read_text(encoding="utf-8", errors="replace")
        if without_init(text):
            raise StoreError(f"{module} begins with `prelude`: without Lean's own Init its axioms and notions can be others")
        refuse_other_imports(project, before)       # the same .olean files are read again after the check
        packages, pins = _packages(project)[0], lemmacert.env_pins(project)
        t0 = time.monotonic()
        a = checker(project, module)
        findings = [str(x) for x in a.get("findings", ["no answer"])]
        if findings:
            verdict = "REJECT" if any("rejects" in x for x in findings) else "ERROR"
            return {"verdict": verdict, "module": module, "reasons": findings}
        if a.get("reused") or not any(str(n).endswith(KERNELS_NOTE) for n in a.get("notes", [])):
            return {"verdict": "ERROR", "module": module, "reasons": ["no record that both kernels ran and accepted"]}
        try:
            after = local_modules(project, module, source)
        except StoreError:          # a source that is no longer the text of the build
            after = {}
        if after != before or _packages(project)[0] != packages or lemmacert.env_pins(project) != pins:
            raise StoreError("a source, an .olean file, lake-manifest.json or a pin changed while the check ran")
        other = [m for m, s in before.items() if loaded(m, a["lean_path"]) != s["olean_sha256"]]
        if other:
            raise StoreError(f"{other[0]}: the kernels read another module of that name, not the one built from {project}: "
                             "a package has it too, and Lean looks there first")
        rows: list[Doc] = a["rows"]
        thms = sorted(shown(r["name"]) for r in rows if r["kind"] == "thm")
        top = _git_top(project)
        h: Doc = {"schema": MODULE_SCHEMA, "signed": False, "notice": NOTICE, "module": module,
                  "project": Path(os.path.relpath(project, top)).as_posix() if top else str(project),
                  "source_sha256": before[module]["sha256"], "sources": before, "packages": packages,
                  "toolchain": a["toolchain"], "pins": a["pins"], "closure_sha256": a["closure_sha256"],
                  "closure_declarations": a["closure_declarations"], "leanchecker": "PASS", "nanoda": "PASS",
                  "axioms": a["axioms"], "declarations": len(rows), "theorems": thms, "imported": a["imported"],
                  "not_replayed": a["skipped"],
                  "text_unmatched": unmatched(text, thms)}
        h["key"] = content_key(h, rows)
        h["run"] = {"at": _now(), "host": socket.gethostname(), "seconds": round(time.monotonic() - t0, 1),
                    "gate_commit": run._git_head()}  # pyright: ignore[reportPrivateUsage]
        h = sealed(h)
        problems = module_problems(h, rows) + environment_problems(h, project, source)
        if problems:
            return {"verdict": "ERROR", "module": module, "reasons": problems}
        data = encode(h, rows)

        def same(old: bytes) -> bool:
            try:
                oh, orows = read_module(old)
            except ValueError:
                return False
            return _content(oh) == _content(h) and orows == rows and module_problems(oh, orows) == []

        p = d / "modules" / f"{h['key']}.jsonl"
        put(p, data, same)
        res: Doc = {"verdict": "ACCEPT", "module": module, "signed": False, "notice": NOTICE, "stored": str(p),
                    "key": h["key"], "declarations": len(rows), "theorems": len(thms), "axioms": h["axioms"],
                    "closure_declarations": h["closure_declarations"], "seconds": h["run"]["seconds"]}
        if h["text_unmatched"] or h["not_replayed"]:    # said, not hidden: the certificate does not speak for these
            res["not_covered"] = sorted({*h["text_unmatched"], *h["not_replayed"]})
        if out is not None:         # the copy beside the paper follows the newest build, so this one is replaced
            cp = out / f"{module}{SUFFIX}"
            tmp = cp.with_name(f".{cp.name}.{uuid.uuid4().hex}.tmp")
            try:
                out.mkdir(parents=True, exist_ok=True)
                try:
                    _write_new(tmp, p.read_bytes())
                    os.replace(tmp, cp)
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as e:
                return res | {"verdict": "ERROR", "reasons": [f"stored, but not copied to {cp}: {type(e).__name__}: {e}"]}
            res["copy"] = str(cp)
        return res
    except (StoreError, OSError, ValueError, KeyError, TypeError) as e:
        return {"verdict": "ERROR", "module": module, "reasons": [f"nothing stored: {e}"]}


# ------------------------------------------------------------------ what is missing

LOCAL = "not kept"


@dataclass(frozen=True)
class Item:
    """Something that was made. state: `not stored`, `unknown` (a check began; its end is not recorded), or `not kept`
    (a cloud session: stored on that machine, with no pushed copy in the repository)."""
    kind: str           # module, certificate or theorem
    name: str
    state: str
    content: str        # hash of what was made: made again with other content, it is another item
    mtime: float
    why: str = ""
    command: str = ""

    @property
    def id(self) -> str:
        return f"{self.kind}:{self.name}:{self.content}:{self.state}"


def _py() -> str:
    """The start of a command for any shell: with the checkout, where only $CUSTODES_ROOT names it (a pip install)."""
    root = f"CUSTODES_ROOT={shlex.quote(str(run.CUSTODES))} " if os.environ.get("CUSTODES_ROOT") else ""
    return f"{root}PYTHONPATH={shlex.quote(str(Path(__file__).resolve().parents[1]))} python3 -m custodes_cert."


def tool_command(cert: Path) -> str:
    return f"{_py()}run {shlex.quote(str(cert.resolve()))}"


def theorem_command(decl: str, imports: Iterable[str], physcheck: Path | None) -> str:
    words = [decl, *(x for m in imports for x in ("--import", m))]
    words += ["--physcheck", str(physcheck.resolve())] if physcheck is not None else []
    return f"{_py()}lemmacert certify {shlex.join(words)}"


def module_command(module: str, project: Path) -> str:
    return f"{_py()}certstore module {module} --project {shlex.quote(str(project))}"


def _git_files(top: Path, *patterns: str) -> list[Path]:
    r = subprocess.run(["git", "-C", str(top), "ls-files", "-co", "--exclude-standard", "-z", "--", *patterns],
                       capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise StoreError(f"git ls-files failed in {top}: {r.stderr.decode(errors='replace').strip()}")
    return [top / p for p in r.stdout.decode("utf-8", "surrogateescape").split("\0") if p]


def projects(root: Path) -> list[Path]:
    """Every Lean project of a checkout that has built modules; `root` itself when it is one outside git."""
    top = _git_top(root)
    files = _git_files(top, "lakefile.toml", "lakefile.lean", "*/lakefile.toml", "*/lakefile.lean") if top else \
        [p for p in (root / "lakefile.toml", root / "lakefile.lean", root / "lean" / "lakefile.toml") if p.is_file()]
    return sorted({f.parent for f in files if (f.parent / ".lake" / "build" / "lib" / "lean").is_dir()})


@dataclass
class _Known:
    """What is stored: module name -> headers that hold, and the hashes of the Lean files that were accepted (a record
    that holds has the text of each)."""
    modules: dict[str, list[tuple[Path, Doc]]] = field(default_factory=dict[str, list[tuple[Path, Doc]]])
    lean: set[str] = field(default_factory=set[str])
    other: list[str] = field(default_factory=list[str])     # records that hold, of another emitter: their file names


@dataclass
class Seen:
    """What one question to many checkouts found out about the files of the store they share, kept under the bytes
    themselves: every file is read each time, and other bytes are examined afresh. For one run, never stored."""
    modules: dict[bytes, Doc | None] = field(default_factory=dict[bytes, "Doc | None"])
    verdicts: dict[tuple[Path, bytes, bytes], tuple[str, str] | None] = \
        field(default_factory=dict[tuple[Path, bytes, bytes], "tuple[str, str] | None"])


def _module_header(data: bytes, seen: Seen) -> Doc | None:
    """The header of a module certificate that holds by itself, else None."""
    if data not in seen.modules:
        try:
            h, rows = read_module(data)
            seen.modules[data] = None if module_problems(h, rows) else h
        except ValueError:
            seen.modules[data] = None
    return seen.modules[data]


def _verdict_holds(p: Path, seen: Seen) -> tuple[str, str] | None:
    """(emitter state, sha256 of the Lean text) of a verdict record that holds, else None."""
    try:
        data = p.read_bytes()
        rec: object = json.loads(data)
        if not schema.is_obj(rec):
            return None
        cert = (p.parent.parent / "certificates" / f"{rec.get('certificate_sha256')}.json").read_bytes()
        k = (p, data, cert)
        if k not in seen.verdicts:
            problems, state = examine(p, (data, cert))
            seen.verdicts[k] = None if problems else (state, str(rec["lean_sha256"]))
        return seen.verdicts[k]
    except (OSError, ValueError, RecursionError):
        return None                 # `examine` finds a problem in each of these cases


def _known(store: Path | None, tops: Iterable[Path], seen: Seen) -> _Known:
    d = folder(store)
    kn = _Known()
    copies = [p for t in tops for p in _git_files(t, f"*{SUFFIX}")]
    for p in [*sorted((d / "modules").glob("*.jsonl")), *copies]:
        try:
            h = _module_header(p.read_bytes(), seen)
        except OSError:
            continue
        # None: not a certificate that holds; what it stands for stays on the list
        if h is not None and (p in copies or p.stem == h["key"]):
            kn.modules.setdefault(str(h["module"]), []).append((p, h))
    for p in sorted((d / "verdicts").glob("*.json")):
        held = _verdict_holds(p, seen)
        if held is not None:
            if held[0] != SAME:
                kn.other.append(p.name)
            kn.lean.add(held[1])
    return kn


def _kept(copy: Path) -> str:
    """"" unless HEAD holds this file with these bytes; "pushed" if every commit that touched it is on a branch of a
    remote, as far as this clone knows, else "committed"."""
    def git(*a: str) -> str | None:
        r = subprocess.run(["git", "-C", str(copy.parent), *a], capture_output=True, text=True, timeout=30,
                           stdin=subprocess.DEVNULL)
        return r.stdout.strip() if r.returncode == 0 else None
    here = git("hash-object", copy.name)
    if not here or git("rev-parse", "-q", "--verify", f"HEAD:./{copy.name}") != here:
        return ""
    return "pushed" if git("rev-list", "-1", "HEAD", "--not", "--remotes", "--", copy.name) == "" else "committed"


def _keep(module: str, hits: list[tuple[Path, Doc]]) -> tuple[str, str] | None:
    """On a cloud machine: (why a stored module is not kept, what keeps it), or None if a pushed copy exists."""
    copies = [(_kept(p), p) for p, _ in hits if p.name.endswith(SUFFIX)]
    if any(k == "pushed" for k, _ in copies):
        return None
    why = "stored, but this cloud machine is not kept: "
    if copies:
        k, p = max(copies)
        d, n = shlex.quote(str(p.parent)), shlex.quote(p.name)
        push = f"git -C {d} push -u origin HEAD"        # a new branch has no upstream yet
        if k:
            return why + f"{p} is committed and not pushed", push
        return why + f"{p} is not committed", f"git -C {d} add {n} && git -C {d} commit -m 'Module certificate' -- {n} && {push}"
    return why + "until a copy is committed and pushed, it is lost with the machine", \
        f"cp {shlex.quote(str(hits[0][0]))} DIR/{module}{SUFFIX}    (DIR: a folder of the repository; then commit and push it)"


def _theorem_item(note: Path, store: Path) -> Item | None:
    """The theorem certificate a note names, or None if the store holds it by now or the note is gone."""
    try:
        data, mtime = note.read_bytes(), note.stat().st_mtime
    except OSError:
        return None
    try:
        j: object = json.loads(data)
    except ValueError:
        j = None
    if not schema.is_obj(j) or not HEX.fullmatch(str(j.get("reuse_key"))):
        return Item("theorem", note.name, "not stored", _sha(data), mtime, "accepted, not stored; the note does not say which "
                    "theorem", f"certify it again, then delete {shlex.quote(str(note))}")
    key = str(j["reuse_key"])
    if lemmacert.holds(lemmacert.cert_path(store, key), key):
        return None
    return Item("theorem", str(j.get("theorem")), "not stored", key, mtime, f"accepted, not stored: {j.get('reason')}",
                str(j.get("command")))


def missing(roots: Iterable[Path], store: Path | None = None, cloud: bool = False,
            notes: list[str] | None = None, seen: Seen | None = None) -> list[Item]:
    """Everything made in the checkouts at `roots` that is not stored, compared by content. No Lean, no kernel. To
    `notes` goes what is worth saying and is not missing. `seen`: one for all calls of one run, to examine a file of
    the store once."""
    roots = [r.expanduser().resolve() for r in roots]
    tops = {t for r in roots if (t := _git_top(r)) is not None}
    kn = _known(store, sorted(tops), seen if seen is not None else Seen())
    if kn.other and notes is not None:
        notes.append(f"{OTHER.upper()}: {len(kn.other)} stored certificate(s) hold a Lean text that this checkout's emitter "
                     f"does not give; they stand and are not missing, e.g. {kn.other[0]}")
    out: list[Item] = []
    for proj in sorted({p for r in roots for p in projects(r)}):
        lib = proj / ".lake" / "build" / "lib" / "lean"
        tc = (proj / "lean-toolchain").read_text(encoding="utf-8").strip() if (proj / "lean-toolchain").is_file() else ""
        packages = [proj]
        try:
            packages += _packages(proj)[1]
        except (OSError, ValueError):
            pass
        cache: dict[str, str] = {}

        def now(m: str) -> str:
            if m not in cache:
                f = next((o for g in packages if (o := olean_file(g, m)).is_file()), None)  # noqa: B023
                cache[m] = olean_sha(f) if f is not None else "absent"  # noqa: B023
            return cache[m]  # noqa: B023

        for o in sorted(lib.rglob("*.olean")):
            m = ".".join(o.relative_to(lib).with_suffix("").parts)
            mtime = o.stat().st_mtime
            hits = [(p, h) for p, h in kn.modules.get(m, []) if h["toolchain"] == tc and m in h["sources"]
                    and all(now(x) == s["olean_sha256"] for x, s in h["sources"].items())]
            if not hits:
                stale = m in kn.modules
                out.append(Item("module", m, "not stored", now(m), mtime,
                                f"built in {proj}, not certified" + ("; a stored certificate is of other content"
                                                                      if stale else ""), module_command(m, proj)))
            elif cloud and (lost := _keep(m, hits)) is not None:
                out.append(Item("module", m, LOCAL, now(m), mtime, *lost))
    for r in roots:
        for base in {r, r / "custodes"}:
            for f in sorted((base / ".work" / "certs").glob("*.lean")):
                sha = _sha(f.read_bytes())
                if sha in kn.lean:
                    continue
                note, why, cmd, state = f.with_name(f.stem + UNSTORED), "a check began; no verdict is stored", "", "unknown"
                if note.is_file():
                    try:
                        j: object = json.loads(note.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        j = None
                    if schema.is_obj(j) and j.get("lean_sha256") == sha:
                        state, why, cmd = "not stored", f"accepted, not stored: {j.get('reason')}", str(j.get("command"))
                out.append(Item("certificate", f.stem, state, sha, f.stat().st_mtime, why, cmd))
            out += [i for f in sorted((base / ".work" / "certs").glob(f"theorem-*{UNSTORED}"))
                    if (i := _theorem_item(f, folder(store).parent)) is not None]
    return out


def report(items: list[Item], limit: int = 0) -> list[str]:
    """One line per item that is not stored, with its command; one line for the unknown ones together."""
    out: list[str] = []
    named = [i for i in items if i.state != "unknown"]
    for i in named[:limit] if limit else named:
        out.append(f"{i.state.upper()}: {i.kind} {i.name}: {i.why}\n    {i.command}")
    if limit and len(named) > limit:
        out.append(f"... and {len(named) - limit} more: {_py()}certstore missing")
    unknown = [i.name for i in items if i.state == "unknown"]
    if unknown:
        out.append(f"UNKNOWN: {len(unknown)} certificate check(s) began and left no verdict (refused, stopped, or not "
                   f"run from the command line), e.g. {unknown[0]}")
    return out


# ------------------------------------------------------------------ command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.certstore", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("module", help="certify a built Lean module and store it (both kernels run)")
    m.add_argument("modules", nargs="+")
    m.add_argument("--out", type=Path, help="also write MODULE" + SUFFIX + " to this folder")
    c = sub.add_parser("check", help="check stored records or module certificates; no Lean")
    c.add_argument("files", nargs="+", type=Path)
    for p in (m, c):
        p.add_argument("--project", type=Path, help="the Lean project")
        p.add_argument("--source", type=Path, help="the module's source file")
    s = sub.add_parser("missing", help="name what was made and is not stored; no Lean")
    s.add_argument("--root", type=Path, action="append", help="a checkout or Lean project (default: this checkout)")
    s.add_argument("--json", action="store_true")
    r = sub.add_parser("_replay")
    r.add_argument("module")
    r.add_argument("--project", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "_replay":
        ans = _replay(a.project, a.module, a.work)
        (a.work / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        return 0
    if a.cmd == "module":
        if a.source is not None and len(a.modules) > 1:
            print("certstore: --source names the source of one module", file=sys.stderr)
            return 2
        codes: list[int] = []
        for name in a.modules:
            res = certify_module(name, a.project or api.root() / "lean", a.source, a.out)
            print(json.dumps(res, indent=1, ensure_ascii=False))
            codes.append({"ACCEPT": 0, "REJECT": 1}.get(str(res["verdict"]), 2))
        return max(codes)
    if a.cmd == "check":
        bad = 0
        for f in a.files:
            problems, state = examine(f) if f.suffix == ".json" else (check_module(f, a.project, a.source), "")
            bad += bool(problems)
            print(f"{'REFUSED' if problems else 'HOLDS'}: {f} ({NOTICE})")
            for x in problems:
                print(f"  {x}")
            if state in EMITTER:
                print(f"  {state}: {EMITTER[state]}")
            if not problems and f.suffix != ".json":
                h = read_module(f.read_bytes())[0]
                for x in sorted({*h.get("text_unmatched", []), *h.get("not_replayed", [])}):
                    print(f"  not covered, as when it was made: {x}")
        return 1 if bad else 0
    notes: list[str] = []
    try:
        items = missing(a.root or [api.root()], cloud=os.environ.get("CLAUDE_CODE_REMOTE") == "true", notes=notes)
    except (StoreError, OSError, subprocess.TimeoutExpired) as e:
        print(f"certstore: the list could not be made: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps([{**i.__dict__, "id": i.id} for i in items], indent=1, ensure_ascii=False))
    else:
        print("\n".join(report(items)) or "nothing missing")
    for x in notes:
        print(x, file=sys.stderr if a.json else sys.stdout)
    return 1 if any(i.state in ("not stored", LOCAL) for i in items) else 0


if __name__ == "__main__":
    sys.exit(main())
