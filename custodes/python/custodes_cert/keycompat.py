"""Read-time key compatibility (owner, 19 December 2026: "the old data should still be there, no? So use that just
fix the compatibility").

When a reuse key changes its definition, the records written under the old definition are still in the ledger. A
lookup that misses under the new key may accept such a record, read-only, under one rule:

  (a) the ledger verified when it was opened, exactly as gates/g3_replay.py demands (signed head
      against keys/allowed_signers with keys/revoked, hash chain, checkpoints), and the record is alive: its key is
      not revoked, its record file hashes to the ledger entry, every node key it names is alive with its certificate
      file intact and its cached export files hash to the record (`custodes-decide` says so: declledger.look_at_unit,
      declledger.pathb_counts; this module only asks);
  (b) every input of the new key is provably identical to the record's inputs. The old key is recomputed from
      today's inputs under the old definition; only a record whose key equals it is considered, so (sha256
      preimage) its modules, emitted sources, .olean content and policy are today's. The one input the two
      definitions spell differently, the checking code, must be identical under the NEW definition: the old key
      names the code by file bytes, which pins one committed version of the keyed files, and that version's
      syntax-tree digest must equal today's. A record whose code is not a committed version (a dirty tree) has no
      provable code input and is not accepted. The one exception is a pair of code versions admitted by WRAPPER_RULES
      with a signed passing regression result (`result_problem`); for exactly that pair, records that name their code
      by syntax trees, as every record since PR 107 does, are looked up as well.

A change of what the declaration hashes cover (declcert.FACTS) has no rule here and can have none: the scheme is in the
policy, the old keys are recomputed with today's policy, and so no record of an earlier scheme is ever found.

Nothing is written: no ledger line, no record file, no pin. A record accepted this way is reported as
"reused (compat: old-scheme record <key>)"; REUSED is never PASS. This module is outside every reuse key: it is not
in g3_replay's code hash, and python/custodes_cert is excluded from the self-test key. `install_g3` is called from
g3_replay's `gate()`, which is exempt from the key (KEY_EXEMPT), so wiring it in re-keys nothing either;
tools/key_screen.py checks that against tests/golden_reuse_keys.json.

In a release run: a warm release (the default, A30 as amended 19 December 2026: "Reuse signed receipts. I'll do cold
on v0.2.") classifies like any run, since an acceptance proves the inputs identical; a cold release
(CUSTODES_G3_RELEASE_COLD=1, set by the runner's --release --cold) classifies nothing.

RULES names the old-to-new rules this module understands; a key change recorded in the golden file may cite one.

Standard library only (plus custodes_cert.decide, declledger, passledger, sign, certbatch; git for the code versions)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import cast

from . import certbatch, decide, declledger, passledger, sign

Json = dict[str, object]

RULE_G3_CODE_BYTES = "g3-code-bytes-v1"
RULE_SELFTEST_INPUTS = "selftest-inputs-by-name"
RULE_G3_WRAPPER = "g3-wrapper-regression-v1"
RULES: dict[str, str] = {
    RULE_G3_CODE_BYTES: "G3 unit and path B keys written before PR 107 hashed the checking code by file bytes "
                        "(name:sha256 lines); since PR 107 the code input is each Python file's syntax tree less "
                        "docstrings and KEY_EXEMPT. Every other input is spelled the same way.",
    RULE_SELFTEST_INPUTS: "self-test full-run records: a record under another key is accepted when every input of "
                          "the current key appears in it under the same name with the same sha256.",
    RULE_G3_WRAPPER: "G3 unit and path B records whose checking code differs from today's only in the wrapper "
                     "changes a targeted regression test showed cannot change a verdict: admissible across exactly "
                     "the (old code, today's code) pairs in WRAPPER_RULES, each citing its test and the hash of a "
                     "signed result file in the checkout that says the test passed for that pair.",
}


@dataclass(frozen=True)
class WrapperRule:
    """One admitted code pair (RULE_G3_WRAPPER). A record whose code input is `old_bytes` (old scheme) and whose
    code has syntax-tree digest `old_ast` counts as checked by today's code when today's digest is `new_ast`:
    `test` compared both versions on stored exports and fixtures, with sabotages, and gave the result file whose
    sha256 is `result_sha256`. The rule counts only while `result_problem` finds nothing wrong with that file."""
    commit: str
    old_bytes: str
    old_ast: str
    new_ast: str
    test: str
    result_sha256: str
    note: str


WRAPPER_RULES: tuple[WrapperRule, ...] = (
    WrapperRule(commit="381ea76ad8a1fc6cbc599b05d8c1e1e4d46bc209",
                old_bytes="88029e164f2402ed5c56cfe8aa3a1412cc634f675c586fedcea6e9df217da03f",
                old_ast="c9f7b391af780c6fbe329f10abc4268d6865309b86840246ef2129431cfd8086",
                new_ast="ee4fc5abea10834f1d7bcac6fe9fd5511350c8cb9f37dd373b17ea9259b2d744",
                test="tests/test_digest_flags.py",
                result_sha256="5d4881f5466d1c1c22cd1b09fd4f675b2d0681511b2d5e5fd2a0d6d3f31a024d",
                note="hotfix 0.1.9.1: the digest program of G3 is compiled with -O3 -DNDEBUG"),
)
RESULTS_REL = Path("tests") / "fixtures" / "g3_wrapper_results"     # <result_sha256>.json, its signature beside it
RESULT_KIND = "wrapperresult"                                       # the sign.NAMESPACES entry
RESULT_SCHEMA = "custodes.wrapperresult/1"


# Who signs a real result: the run that ran `test`, with the battery key, right after the test passed. A person who
# edits or adds a file here signs nothing, so a hand-written result is refused. The author approved this namespace for
# the battery key on 29 December 2026 (docs/KEY_CUSTODY.md).
def result_problem(r: WrapperRule, custodes: Path) -> str | None:
    """None if the regression result that `r` cites is in the checkout, hashes to the citation, is signed in its own
    namespace by a key of keys/allowed_signers that is not revoked, and says that `r.test` passed for exactly this
    code pair; else why not."""
    p = custodes / RESULTS_REL / f"{r.result_sha256}.json"
    try:
        raw = p.read_bytes()
    except (OSError, ValueError):
        return "its regression result is not in the checkout"
    if _sha(raw) != r.result_sha256:
        return "its regression result does not hash to the citation"
    try:
        v = sign.verify(p, custodes, RESULT_KIND)
    except (sign.SignError, OSError) as e:
        return f"the signature of its regression result could not be checked ({e})"
    if not v.ok:
        return f"its regression result: {v.reason}"
    try:
        doc: object = json.loads(raw)
    except ValueError:
        return "its regression result is not JSON"
    if not isinstance(doc, dict):
        return "its regression result is not an object"
    said = dict(cast(Json, doc))
    passed = said.pop("passed", None)
    if said != {"schema": RESULT_SCHEMA, "test": r.test, "old_bytes": r.old_bytes, "old_ast": r.old_ast,
                "new_ast": r.new_ast}:
        return "its regression result is for another test or code pair"
    return None if passed is True else "its regression result does not say that the test passed"


UNIT_SCHEMA = "custodes.declledger-unitkey/3"
PATHB_SCHEMA = "custodes.declledger-pathb/3"
MAX_COMMITS = 2000
RELEASE_COLD_ENV = "CUSTODES_G3_RELEASE_COLD"   # g3_replay.RELEASE_COLD_ENV: "1" is a cold release (v0.2)


def compat_label(old_key: str) -> str:
    return f"reused (compat: old-scheme record {old_key[:16]})"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def key_of(doc: Mapping[str, object], code: str) -> str:
    """A unit or path B key: sha256 over the canonical JSON of the key document with its code input."""
    return _sha(json.dumps({**doc, "code": code}, sort_keys=True, separators=(",", ":")).encode())


_SLOT = "@@custodes-keycompat-code@@"


def keyer(doc: Mapping[str, object]) -> Callable[[str], str]:
    """key_of(doc, code) for many codes, serializing the (possibly large) document once."""
    text = json.dumps({**doc, "code": _SLOT}, sort_keys=True, separators=(",", ":"))
    head, sep, tail = text.partition(f'"{_SLOT}"')
    if not sep or _SLOT in tail:
        return lambda code: key_of(doc, code)
    h, t = head.encode(), tail.encode()
    return lambda code: _sha(h + json.dumps(code).encode() + t)


# ------------------------------------------------------------------------------------------- the code input

def keyed_code_paths(gates: Path, custodes: Path, ledger_code: Sequence[str]) -> list[Path]:
    """The files g3_replay._code_hash reads, in its order."""
    return [gates / n for n in ledger_code] + sorted(
        p for p in (gates / "replay").iterdir() if p.is_file() and p.suffix in (".lean", ".toml", ".py")) + [
        custodes / "python" / "custodes_cert" / n for n in ("declcert.py", "declledger.py", "decide.py")] + [
        custodes / "lean" / n for n in decide.KEYED]


def bytes_code_hash(files: Sequence[tuple[str, bytes]]) -> str:
    """The code input as the keys before PR 107 spelled it: sha256 over "name:sha256(bytes)" lines."""
    return _sha("".join(f"{n}:{_sha(b)}\n" for n, b in files).encode())


Digest = Callable[[str, str, frozenset[str]], str]


def ast_code_hash(files: Sequence[tuple[str, bytes]], digest: Digest, exempt: frozenset[str]) -> str:
    """The code input as today's keys spell it (g3_replay._code_hash over the given texts)."""
    return _sha("".join(f"{n}:{digest(n, b.decode('utf-8'), exempt if n == 'g3_replay.py' else frozenset())}\n"
                        for n, b in files).encode())


def keyed_names_changed(old: str, new: str, exempt: frozenset[str]) -> list[str]:
    """Top-level statements of a Python file whose syntax tree (docstrings dropped) differs, exempt names left out."""
    def tops(text: str) -> dict[str, str]:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                b = node.body
                if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                        and isinstance(b[0].value.value, str):
                    node.body = b[1:] or [ast.Pass()]
        out: dict[str, str] = {}
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nm = st.name
            else:
                tg = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
                nm = ",".join(t.id for t in tg if isinstance(t, ast.Name)) or ast.unparse(st)[:48]
            out[nm] = out.get(nm, "") + ast.dump(st, annotate_fields=False)
        return out
    a, b = tops(old), tops(new)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and not set(k.split(",")) <= exempt)


@dataclass(frozen=True)
class CodeVersion:
    """One committed version of the keyed files: its old-scheme and new-scheme code input, and what differs from
    today's checking code under the new scheme (empty when the two are identical)."""
    commit: str
    old_hash: str
    new_hash: str
    changed: tuple[str, ...]


def _git(cwd: Path, *args: str, data: bytes | None = None) -> bytes:
    r = subprocess.run(["git", "-C", str(cwd), *args], input=data, capture_output=True, timeout=600, check=True)
    return r.stdout


def _cat(cwd: Path, specs: Sequence[str]) -> list[bytes | None]:
    """Blob contents for "<commit>:<path>" specs, None where absent (one git cat-file process)."""
    out = _git(cwd, "cat-file", "--batch", data="".join(s + "\n" for s in specs).encode())
    res: list[bytes | None] = []
    i = 0
    for _ in specs:
        nl = out.index(b"\n", i)
        head = out[i:nl].split()
        if len(head) == 3 and head[1] == b"blob":
            size = int(head[2])
            res.append(out[nl + 1:nl + 1 + size])
            i = nl + 1 + size + 1
        else:
            res.append(None)
            i = nl + 1
    return res


def code_versions(custodes: Path, current: Sequence[tuple[str, bytes]], digest: Digest,
                  exempt: frozenset[str]) -> list[CodeVersion]:
    """Every committed version (all refs) of the keyed files, with both spellings of its code input."""
    prefix = _git(custodes, "rev-parse", "--show-prefix").decode().strip()
    top = Path(_git(custodes, "rev-parse", "--show-toplevel").decode().strip())
    custodes = top                                  # every path below is relative to the repository's top
    paths = [f"{prefix}gates/g3_replay.py", f"{prefix}gates/common.py", f"{prefix}gates/replay",
             f"{prefix}python/custodes_cert/declcert.py", f"{prefix}python/custodes_cert/declledger.py"]
    later = [f"{prefix}python/custodes_cert/decide.py", *(f"{prefix}lean/{n}" for n in decide.KEYED)]    # since v0.1.9.1
    commits = _git(custodes, "rev-list", f"--max-count={MAX_COMMITS}", "--all", "--", *paths, *later).decode().split()
    now_hash = ast_code_hash(current, digest, exempt)
    now = dict(current)
    out: list[CodeVersion] = []
    seen: set[str] = set()
    for c in commits:
        ls = _git(custodes, "ls-tree", "--name-only", c, f"{prefix}gates/replay/").decode().split()
        rep = sorted(p for p in ls if Path(p).suffix in (".lean", ".toml", ".py"))
        rels = [paths[0], paths[1], *rep, paths[3], paths[4]]
        blobs = _cat(custodes, [f"{c}:{p}" for p in (*rels, *later)])
        if any(b is None for b in blobs[:len(rels)]):
            continue                                  # the keyed file set did not exist yet in this form
        files = [(Path(p).name, b) for p, b in zip((*rels, *later), blobs, strict=True) if b is not None]
        old = bytes_code_hash(files)
        if old in seen:
            continue
        seen.add(old)
        try:
            new = ast_code_hash(files, digest, exempt)
        except (SyntaxError, UnicodeDecodeError):
            continue
        changed: list[str] = []
        if new != now_hash:
            names = {n for n, _ in files} | set(now)
            for n in sorted(names):
                ob, nb = dict(files).get(n), now.get(n)
                if ob is None or nb is None:
                    changed.append(f"{n} ({'added' if ob is None else 'removed'})")
                elif n.endswith(".py") and digest(n, ob.decode(), exempt if n == "g3_replay.py" else frozenset()) \
                        != digest(n, nb.decode(), exempt if n == "g3_replay.py" else frozenset()):
                    changed += [f"{n}:{x}" for x in keyed_names_changed(ob.decode(), nb.decode(),
                                                                         exempt if n == "g3_replay.py" else frozenset())]
                elif not n.endswith(".py") and ob != nb:
                    changed.append(n)
        out.append(CodeVersion(c, old, new, tuple(changed)))
    return out


# ----------------------------------------------------------------------------------------- the G3 resolver

@dataclass(frozen=True)
class Hit:
    old_key: str
    seq: int
    rel: str
    cert: str
    commit: str


@dataclass
class G3Compat:
    """Old-scheme lookups against one verified ledger. `versions`: committed code versions; only those whose
    new-scheme code input equals today's (`current`), or that an admitted wrapper rule pairs with today's, are
    eligible (rule b)."""
    g3: ModuleType
    lg: declledger.Ledger
    store: Path
    current: str
    versions: list[CodeVersion]
    lock: threading.Lock = field(default_factory=threading.Lock)
    checked: dict[WrapperRule, str | None] = field(default_factory=dict[WrapperRule, str | None])

    def problem(self, r: WrapperRule) -> str | None:
        """result_problem(r) against this checkout (never a target's own keys), looked at once per run."""
        with self.lock:
            if r not in self.checked:
                self.checked[r] = result_problem(r, cast(Path, self.g3.CUSTODES))
            return self.checked[r]

    def rule_for(self, v: CodeVersion) -> WrapperRule | None:
        """The admitted rule for exactly the pair (code version `v`, today's code). Rules never chain."""
        return next((r for r in WRAPPER_RULES if (r.old_bytes, r.old_ast, r.new_ast)
                     == (v.old_hash, v.new_hash, self.current) and self.problem(r) is None), None)

    @property
    def eligible(self) -> list[CodeVersion]:
        return [v for v in self.versions if v.new_hash == self.current or self.rule_for(v) is not None]

    def spellings(self, v: CodeVersion) -> tuple[str, ...]:
        """The code inputs under which a record written by `v` is looked up: its file bytes; and its syntax trees, as
        records since PR 107 spell it, only when an admitted rule names the pair. Without a rule such a record has
        other code than today's and stays refused."""
        by_ast = v.new_hash != self.current and self.rule_for(v) is not None
        return (v.old_hash, v.new_hash) if by_ast else (v.old_hash,)

    def rule_note(self, commit: str) -> str:
        """How a version is admitted: identical code, or the wrapper rule with its test and result hash."""
        for v in self.versions:
            if v.commit == commit and v.new_hash != self.current:
                r = self.rule_for(v)
                if r is not None:
                    return f"; rule {RULE_G3_WRAPPER}: {r.test}, result sha256 {r.result_sha256[:16]}"
        return ""

    @classmethod
    def build(cls, g3: ModuleType, lg: declledger.Ledger, store: Path) -> G3Compat:
        gates, custodes = cast(Path, g3.GATES), cast(Path, g3.CUSTODES)
        paths = keyed_code_paths(gates, custodes, cast(Sequence[str], g3.LEDGER_CODE))
        cur = [(p.name, p.read_bytes()) for p in paths]
        digest = cast(Digest, g3.code_digest)
        exempt = cast(frozenset[str], g3.KEY_EXEMPT)
        return cls(g3, lg, store, cast(Callable[[], str], g3._code_hash)(),
                   code_versions(custodes, cur, digest, exempt))

    def summary(self) -> str:
        n = len(self.eligible)
        w = sum(1 for v in self.eligible if v.new_hash != self.current)
        bad = [f"; rule {r.old_ast[:12]} to {r.new_ast[:12]} refused: {why}" for r in WRAPPER_RULES
               if r.new_ast == self.current and (why := self.problem(r)) is not None]
        return (f"key compat ({RULE_G3_CODE_BYTES}): {len(self.versions)} committed code version(s), {n} admissible "
                f"({n - w} with today's checking code, {w} by {RULE_G3_WRAPPER})"
                + ("" if n else ": no old-scheme record can be accepted (rule b)") + "".join(bad))

    # the key documents, exactly as g3_replay.unit_key and pathb_keys build them less the code input
    # (tests/test_keycompat.py pins the equality)

    def unit_doc(self, host: Path, mods: Sequence[str], sources: Mapping[str, str]) -> Json:
        imports: set[str] = set()
        for s in sources.values():
            imports.update(certbatch.imports_in(s))
        content = cast(Callable[[Path, list[str], Iterable[str]], object], self.g3._content_of)
        policy = cast(Callable[[Path], str], self.g3.policy_of)
        return {"schema": UNIT_SCHEMA, "modules": sorted(mods),
                "sources": {m: _sha(s.encode()) for m, s in sorted(sources.items())},
                "content": content(host, sorted(set(mods) | imports), sources), "policy": policy(host)}

    def pathb_docs(self, host: Path, mods: Sequence[str], sources: Mapping[str, str]) -> dict[str, Json]:
        content = cast(Callable[[Path, list[str], Iterable[str]], object], self.g3._content_of)
        pol = cast(Callable[[Path], str], self.g3.policy_of)(host)
        table = cast(Callable[[Path], tuple[dict[str, object], object]], self.g3.module_table)
        files, _ = table(host)
        out: dict[str, Json] = {}
        for m in mods:
            roots = {m} | {x for x in (*mods, *files) if x.startswith(m + ".")}
            if m in sources:
                roots |= set(certbatch.imports_in(sources[m]))
            out[m] = {"schema": PATHB_SCHEMA, "module": m, "content": content(host, sorted(roots), sources),
                      "source": _sha(sources[m].encode()) if m in sources else None, "policy": pol}
        return out

    # rule (a) on one old-scheme record

    def unit_problem(self, old: str) -> str | None:
        """None if the unit record under `old` is alive and intact, its cached export included, else why not."""
        u = declledger.look_at_unit(self.lg, self.store, old)
        if u is None:
            return "not in the ledger"
        if u.record is None:
            return u.why
        if not u.whole:
            return f"{len(u.dead)} node key(s) of the record do not count: {next(iter(u.dead.values()), 'it names none')}"
        return None if u.cached else "a cached export file is missing or not the recorded one"

    def find_unit(self, doc: Mapping[str, object], versions: Iterable[CodeVersion] | None = None
                  ) -> tuple[Hit | None, list[tuple[CodeVersion, str, str]]]:
        """The first eligible old-scheme record that passes rule (a), and every old-scheme record found for `doc`
        under any version given (with the reason it was not accepted)."""
        refused: list[tuple[CodeVersion, str, str]] = []
        kf = keyer(doc)
        elig = {v.commit for v in self.eligible}
        for v, old in ((v, kf(c)) for v in (self.versions if versions is None else versions)
                       for c in self.spellings(v)):
            if old not in self.lg.units:
                continue
            if v.commit not in elig:
                refused.append((v, old, "checking code differs: " + ", ".join(v.changed)))
                continue
            why = self.unit_problem(old)
            if why is None:
                seq, rel, cert = self.lg.units[old]
                return Hit(old, seq, rel, cert, v.commit), refused
            refused.append((v, old, why))
        return None, refused

    def find_pathb(self, doc: Mapping[str, object], module: str, versions: Iterable[CodeVersion] | None = None
                   ) -> tuple[Hit | None, list[tuple[CodeVersion, str, str]]]:
        refused: list[tuple[CodeVersion, str, str]] = []
        kf = keyer(doc)
        elig = {v.commit for v in self.eligible}
        for v, old in ((v, kf(c)) for v in (self.versions if versions is None else versions)
                       for c in self.spellings(v)):
            p = self.lg.pathb.get(old)
            if p is None:
                continue
            if v.commit not in elig:
                refused.append((v, old, "checking code differs: " + ", ".join(v.changed)))
            elif not declledger.pathb_counts(self.lg, old, module):
                refused.append((v, old, "revoked"))
            elif p[1] != module:
                refused.append((v, old, f"recorded for module {p[1]}, not {module}"))
            else:
                return Hit(old, p[0], "", "", v.commit), refused
        return None, refused


# ------------------------------------------------------------------------------- the hook in g3_replay.gate()

REUSED, COMPAT, RECOMPUTE = "reused", "reused by compat", "recompute"


@dataclass(frozen=True)
class Outcome:
    """What a lookup under `key` gives: reused (new-scheme record), reused by compat (old-scheme record `hit`) or
    recompute, with the reason."""
    item: str
    key: str
    status: str
    reason: str
    hit: Hit | None = None


def classify_unit(c: G3Compat, item: str, key: str, doc: Mapping[str, object]) -> Outcome:
    if key in c.lg.units:
        why = c.unit_problem(key)
        if why is None:
            return Outcome(item, key, REUSED, f"ledger unit {key[:16]} alive, every node key alive")
        return Outcome(item, key, RECOMPUTE, f"ledger unit {key[:16]}: {why}")
    hit, refused = c.find_unit(doc)
    if hit is not None:
        return Outcome(item, key, COMPAT, compat_label(hit.old_key) + f" (ledger line {hit.seq}, code of "
                       f"{hit.commit[:12]}{c.rule_note(hit.commit)})", hit)
    if refused:
        v, old, why = refused[0]
        return Outcome(item, key, RECOMPUTE, f"old-scheme record {old[:16]} (code of {v.commit[:12]}) has today's "
                       f"modules, sources, content and policy, but is not accepted: {why}")
    return Outcome(item, key, RECOMPUTE, "no record under the new key, and no old-scheme record has today's inputs "
                   "(modules, sources, .olean content or policy changed, or its code is not a committed version)")


def classify_pathb(c: G3Compat, item: str, key: str, doc: Mapping[str, object], module: str) -> Outcome:
    if key in c.lg.pathb:
        if declledger.pathb_counts(c.lg, key, module):
            return Outcome(item, key, REUSED, f"ledger path B {key[:16]} alive")
        return Outcome(item, key, RECOMPUTE, f"ledger path B {key[:16]} revoked")
    hit, refused = c.find_pathb(doc, module)
    if hit is not None:
        return Outcome(item, key, COMPAT, compat_label(hit.old_key) + f" (ledger line {hit.seq}, code of "
                       f"{hit.commit[:12]}{c.rule_note(hit.commit)})", hit)
    if refused:
        v, old, why = refused[0]
        return Outcome(item, key, RECOMPUTE, f"old-scheme record {old[:16]} (code of {v.commit[:12]}) has today's "
                       f"content, source and policy, but is not accepted: {why}")
    return Outcome(item, key, RECOMPUTE, "no record under the new key, and no old-scheme record has today's inputs")


def summary_lines(step: str, outcomes: Sequence[Outcome], kind: str) -> list[str]:
    """The run report's reuse lines (custodes_cert.runner reads every line that starts with "REUSE ")."""
    n = {s: sum(1 for o in outcomes if o.status == s) for s in (REUSED, COMPAT, RECOMPUTE)}
    out = [f"REUSE {step} {kind}: {len(outcomes)} looked up: {n[REUSED]} reused, {n[COMPAT]} reused by compat, "
           f"{n[RECOMPUTE]} recomputed"]
    reasons: dict[str, list[str]] = {}
    for o in outcomes:
        if o.status != REUSED:
            reasons.setdefault(f"{o.status}: {o.reason}", []).append(o.item)
    for why, items in sorted(reasons.items()):
        shown = ", ".join(items[:4]) + (f" and {len(items) - 4} more" if len(items) > 4 else "")
        out.append(f"REUSE {step} {kind}:   {len(items)} {why} [{shown}]")
    return out


@dataclass
class _State:
    compat: G3Compat | None = None
    units: dict[str, Hit] = field(default_factory=dict[str, Hit])
    pathb: dict[str, tuple[str, Hit]] = field(default_factory=dict[str, tuple[str, Hit]])
    unit_outcomes: list[Outcome] = field(default_factory=list[Outcome])
    pathb_outcomes: list[Outcome] = field(default_factory=list[Outcome])
    lock: threading.Lock = field(default_factory=threading.Lock)
    lrun: object = None

    def active(self) -> G3Compat | None:
        """The compat layer for this run: on in a warm release (the default, A30 as amended 19 December 2026: an
        acceptance proves the inputs identical, so it is a verified path), off in a cold release
        (CUSTODES_G3_RELEASE_COLD=1, set by the runner's --release --cold)."""
        if self.compat is None:
            return None
        if getattr(self.lrun, "release", False) and os.environ.get(RELEASE_COLD_ENV) == "1":
            return None
        return self.compat


def install_g3(g3: ModuleType) -> None:
    """Wrap g3_replay's ledger lookups (open_ledger_run, unit_key, pathb_keys, cached_unit, finish_ledger) so that a
    miss under the new key consults old-scheme records under the rule of the module docstring. Keys are computed
    by the original functions and returned unchanged; accepted records are made visible to this run's lookups in
    memory only (nothing is written)."""
    if getattr(g3, "_keycompat_installed", False):
        return
    setattr(g3, "_keycompat_installed", True)
    st = _State()
    o_open = cast(Callable[..., object], g3.open_ledger_run)
    o_unit = cast(Callable[..., str], g3.unit_key)
    o_pathb = cast(Callable[..., dict[str, str]], g3.pathb_keys)
    o_cached = cast(Callable[..., declledger.UnitLook | None], g3.cached_unit)
    o_finish = cast(Callable[..., None], g3.finish_ledger)

    def open_ledger_run(rep: object, keys_root: Path) -> object:
        lrun = o_open(rep, keys_root)
        with st.lock:                                  # one ledger run per gate() call: start clean
            st.lrun = lrun
            st.compat = None
            st.units.clear()
            st.pathb.clear()
            st.unit_outcomes.clear()
            st.pathb_outcomes.clear()
        if lrun is not None:
            try:
                st.compat = G3Compat.build(g3, cast(declledger.Ledger, getattr(lrun, "lg")),
                                           cast(Path, getattr(lrun, "store")))
                getattr(rep, "note")(st.compat.summary())
            except (OSError, ValueError, SyntaxError, subprocess.SubprocessError) as e:
                st.compat = None
                getattr(rep, "note")(f"key compat: off ({type(e).__name__}: {e}); only new-scheme records count")
        return lrun

    def unit_key(label: str, host: Path, mods: list[str], sources: dict[str, str]) -> str:
        k = o_unit(label, host, mods, sources)
        c = st.active()
        if c is None:
            return k
        o = classify_unit(c, label, k, c.unit_doc(host, mods, sources))
        with st.lock:
            st.unit_outcomes.append(o)
            if o.hit is not None:
                c.lg.units[k] = (o.hit.seq, o.hit.rel, o.hit.cert)     # in memory, this run only
                st.units[k] = o.hit
        return k

    def pathb_keys(host: Path, mods: list[str], sources: dict[str, str]) -> dict[str, str]:
        out = o_pathb(host, mods, sources)
        c = st.active()
        if c is None:
            return out
        docs = c.pathb_docs(host, mods, sources)
        for m, k in out.items():
            o = classify_pathb(c, m, k, docs[m], m)
            with st.lock:
                st.pathb_outcomes.append(o)
                if o.hit is not None:
                    c.lg.pathb[k] = (o.hit.seq, m)                    # in memory, this run only
                    st.pathb[k] = (m, o.hit)
        return out

    def cached_unit(lrun: object, ukey: str, label: str, rep: object,
                    modules: Sequence[str] = ()) -> declledger.UnitLook | None:
        hit = st.units.get(ukey)
        c = st.compat
        if hit is None or c is None:
            return o_cached(lrun, ukey, label, rep, modules)
        look = declledger.look_at_unit(c.lg, c.store, hit.old_key, modules, bool(getattr(lrun, "release", False)),
                                       os.environ.get(RELEASE_COLD_ENV) == "1")
        if look is not None and look.record is not None and not look.whole and getattr(lrun, "release", False):
            # replay says that a release does not use it, and records nothing; its cached export lies under the old key
            return replace(look, cached=False)
        if look is None or not look.whole or not look.cached:    # only if files changed since unit_key
            why = "not in the ledger" if look is None else look.why or f"{len(look.dead)} node key(s) do not count"
            getattr(rep, "note")(f"{label}: key compat: old-scheme record {hit.old_key[:16]} no longer usable "
                                 f"({why}); the unit is checked")
            return None
        # the unit is reused whole, so replay never reads a cached export from exports/<new key>; nothing is linked or
        # written here
        how = c.rule_note(hit.commit).lstrip("; ") or "whose syntax-tree digest is today's"
        getattr(rep, "note")(f"{label}: {compat_label(hit.old_key)} (ledger line {hit.seq}, written by checking "
                             f"code {hit.commit[:12]}, {how}; every other input identical by key preimage); "
                             "REUSED, not PASS")
        return look

    def finish_ledger(rep: object, lrun: object, release: bool, cones: list[object]) -> None:
        note = cast(Callable[[str], None], getattr(rep, "note"))
        for k, (m, hit) in sorted(st.pathb.items()):
            how = st.compat.rule_note(hit.commit) if st.compat is not None else ""
            note(f"path B {m}: {compat_label(hit.old_key)} (ledger line {hit.seq}, key {k[:16]}{how}); REUSED, "
                 "not PASS")
        for line in (summary_lines("G3", st.unit_outcomes, "units")
                     + summary_lines("G3", st.pathb_outcomes, "path B modules")):
            note(line)
        o_finish(rep, lrun, release, cones)

    for name, fn in (("open_ledger_run", open_ledger_run), ("unit_key", unit_key), ("pathb_keys", pathb_keys),
                     ("cached_unit", cached_unit), ("finish_ledger", finish_ledger)):
        setattr(g3, name, fn)


# ----------------------------------------------------------------------------------------- the self-test

def selftest_compat(root: Path, inputs: Sequence[tuple[str, str]], step: str,
                    verdicts: Sequence[str]) -> tuple[Path | None, str]:
    """A full-run record of `step` under another key whose signature verifies against `root`'s allowed_signers,
    whose recorded inputs hash to its key, which says it ran every item, and in which every input of the current
    key appears with the same sha256 (RULE_SELFTEST_INPUTS). (path, why) or (None, why not)."""
    try:
        d = passledger.ledger_dir(root)
        key = passledger.key_of(inputs)
    except passledger.LedgerError as e:
        return None, f"no usable pass ledger ({e})"
    stem = step.replace(":", "_").replace("/", "_")
    cur = dict(inputs)
    reasons: list[str] = []
    for p in sorted(d.glob(f"{stem}-*.json")) if d.is_dir() else []:
        if p.name == f"{stem}-{key}.json":
            continue
        v = sign.verify(p, root, passledger.KIND)
        if not v.ok:
            reasons.append(f"{p.name}: {v.reason}")
            continue
        try:
            ent = cast(Json, json.loads(p.read_text(encoding="utf-8")))
            rec = {str(n): str(h) for n, h in cast(list[list[object]], ent["inputs"])}
            rk = passledger.key_of(list(rec.items()))
        except (OSError, ValueError, TypeError, KeyError, passledger.LedgerError):
            reasons.append(f"{p.name}: unreadable")
            continue
        if ent.get("schema") != passledger.SCHEMA or ent.get("step") != step or ent.get("key") != rk:
            reasons.append(f"{p.name}: not a {step} entry whose inputs hash to its key")
        elif ent.get("verdict") not in verdicts or ent.get("complete") is not True:
            reasons.append(f"{p.name}: not a finished full run")
        else:
            missing = sorted(n for n in cur if n not in rec)
            diff = sorted(n for n in cur if n in rec and rec[n] != cur[n])
            if not missing and not diff:
                return p, (f"{compat_label(rk)}: {p.name}, signed by {v.principal}; every input of the current "
                           f"key identical ({RULE_SELFTEST_INPUTS})")
            reasons.append(f"{p.name}: inputs not provably identical (absent: {', '.join(missing) or 'none'}; "
                           f"differ: {', '.join(diff) or 'none'})")
    return None, "; ".join(reasons) or f"no {step} record under any key"
