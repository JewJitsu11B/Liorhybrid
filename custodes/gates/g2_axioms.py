"""G2: axiom audit over every declaration of the target, plus build coverage.

Authoritative for axioms: a Lean metaprogram walks every non-internal constant defined in the
target's modules and collects its axioms (Lean.collectAxioms). It also reports, without failing,
statements whose conclusion is `True` (vacuous); G4 fails if a paper cites one.

Coverage: every .lean file under the target root must be either a module of a declared library
(and actually imported by that library's root) or a declared standalone file. Anything else is an
orphan: never built, so nothing in it is checked.

Heartbeats (decision 4, v0.1.8.1 step 14): a `set_option maxHeartbeats N` is allowed only in a generated
certificate module whose sidecar `<Module>.meta.toml` names its generator and declares `max_heartbeats = N`,
with N at most the ceiling of gates/heartbeat_policy.toml. Each refusal names its rule: heartbeats-undeclared,
heartbeats-not-generated, heartbeats-mismatch, heartbeats-above-ceiling, heartbeats-bad-sidecar. Declared raises
are noted in the report (the value belongs in the signed receipt). The unchanged text is searched for the words
maxHeartbeats, unlock_limits, count_heartbeats and guard_min_heartbeats, and Lean says of a file that has one where it
stands (gates/lean_text.py); a file that Lean cannot read is refused (heartbeats-unreadable). The word maxHeartbeats is a
limit wherever it stands in the code, in every option name (`synthInstance.maxHeartbeats`): where `set_option` gives it no
number, or a macro of the file or of an import may change the number, its value is given as `?`, which no sidecar can
declare. The other words set the limit to 0. A limit that a program of the file sets under no such word is not seen, by
this gate or by any other.

The Lake file of the project is held to the same rule, with `lakefile.meta.toml` as its sidecar: a limit in the
leanOptions, moreLeanArgs or weakLeanArgs of a package, library or program counts as one of the file, and one of
these fields that is not a plain list in a lakefile.lean is refused (heartbeats-unreadable), in a comment too; so is one
in a lakefile.lean that names a command for syntax of its own (`infixl`, `macro`), which may go on with the list, that
has a word which can change how a number is read (`instance`, `OfNat`, `Coe`), an attribute other than
`default_target`, `default_script`, `test_driver` and `lint_driver` or a comment beside one of these (`_TAG`; `@[csimp]` can
swap the function that makes an option), in a comment too, or in its first column anything but a declaration of a short
list (`_DECLARES`). moreServerOptions is for the editor alone and sets nothing for a build.
A lakefile.lean is a program: one that sets these fields without their names is not seen, nor is a declaration outside
that list which has none of those words or attributes and does not begin in the first column.

Emitted certificates (v0.1.8.1 step hb): when the target is the custodes checkout, every certificate JSON matched by
`[emitted] cert_globs` of the policy is emitted through custodes_cert.emit with the limit its sidecar
`<stem>.meta.toml` declares, and the same rule is applied to the emitted source with that sidecar as the
declaration: an emitted `set_option maxHeartbeats` the sidecar does not declare (heartbeats-undeclared), a value
other than the declared one, or a declared value that was not written (heartbeats-mismatch), and 0 or a value above
the ceiling (heartbeats-above-ceiling) are refused. A certificate that does not emit is refused
(heartbeats-unemittable): its source could not be checked.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GateError, Report, Table, all_lean_files,  # noqa: E402
                          glob_files, lib_modules, load_target, main_wrapper, run_audit,
                          run_audit_file, target_arg, toml_loads, TOMLDecodeError)
from gates.lean_text import LIMITS, Found, Lean, Read, by_lean, host_of, raw_hits, read_all, refusal, source  # noqa: E402


def check_decls(rep: Report, decls: list[Table], where: str) -> None:
    for d in decls:
        bad = set(d["axioms"]) - ALLOWED_AXIOMS
        if bad:
            rep.fail(f"{where}: {d['name']} depends on non-standard axioms {sorted(bad)}")
        if d["kind"] == "axiom":
            rep.fail(f"{where}: {d['name']} is an `axiom` declaration")
        for flag in ("unsafe", "partial", "implemented_by", "extern"):
            if d.get(flag):
                rep.fail(f"{where}: {d['name']} is {flag}")
        if d.get("vacuous"):
            rep.note(f"VACUOUS {where}: {d['name']} : {d['pp']}")


def audit_ok(rep: Report, res: Table, where: str) -> bool:
    if res["lean_errors"] or not res["ended"] or res["returncode"] != 0:
        rep.fail(f"{where}: Lean did not complete the audit cleanly "
                 f"(rc={res['returncode']}, errors={len(res['lean_errors'])}): "
                 + "; ".join(res["lean_errors"][:3]))
        return False
    return True


# ---------------------------------------------------------------- heartbeats (decision 4)

HEARTBEAT_POLICY = Path(__file__).resolve().parent / "heartbeat_policy.toml"


def limits_set(found: list[Found]) -> list[str]:
    """Every heartbeat limit among the words that are code, `?` where `set_option` does not give a plain number. The
    commands (`unlock_limits`, `#count_heartbeats in`, `guard_min_heartbeats in`) set the limit to 0."""
    return ["0" if f.word != "maxHeartbeats" else _number(f.value) for f in found]


def _number(value: str) -> str:
    return value if re.fullmatch("[0-9]+", value) else "?"


def load_heartbeat_policy(path: Path = HEARTBEAT_POLICY) -> int:
    """The ceiling (a positive integer); a missing or malformed policy is a gate error, never a pass."""
    try:
        pol = toml_loads(path.read_text())
    except (OSError, TOMLDecodeError) as e:
        raise GateError(f"heartbeat policy {path}: {e}") from e
    c = pol.get("ceiling")
    if not isinstance(c, int) or isinstance(c, bool) or c <= 0:
        raise GateError(f"heartbeat policy {path}: ceiling must be a positive integer, got {c!r}")
    return c


# ------------------------------------------- the limits a Lake file sets for every module of a target

LAKE_ARGS = ("moreLeanArgs", "weakLeanArgs")
LAKE_WORDS = ("leanOptions", *LAKE_ARGS, "maxHeartbeats")
_VALUE = r'([\w.]+|"[^"\\]*")'
_OPTION = re.compile(rf"(?:⟨\s*`([^\s,⟩]+)\s*,\s*{_VALUE}\s*⟩|\{{\s*name\s*:=\s*`([^\s,}}]+)\s*,\s*value\s*:=\s*{_VALUE}\s*\}})")
_ARG = re.compile(r'"([^"\\]*)"')
# space and comments; each comment ends at one place only, so that a search cannot take it for shorter than it is
_GAP = re.compile(r"(?:\s|--[^\n]*(?:\n|\Z)|/-(?![-!])(?:(?!/-|-/)[\s\S])*-/)*")
# what may follow a list: the end, a bracket or comma, an attribute or doc comment, the name of the next field with its `:=`,
# or a word that begins a declaration of Lake or of Lean
_DECLARES = (r"(?:package|lean_lib|lean_exe|input_file|input_dir|extern_lib|target|script|require|post_update|"
             r"(?:module|package|library)_facet|meta|def|abbrev|theorem|structure|private|protected|public|noncomputable|"
             r"partial|unsafe|section|namespace|end|open|set_option|variable)\b")
_FIELD = r"[^\W\d][\w.!?']*\s*:="
_NEXT = re.compile(rf"\Z|[,}}]|@\[|/--|{_FIELD}|{_DECLARES}")
# what a line of a lakefile.lean may begin with, once comments and the insides of strings are out
_LAKE_TAG = r"(?:default_target|default_script|test_driver|lint_driver)"
_LAKE_TAGS = rf"\s*{_LAKE_TAG}\s*(?:,\s*{_LAKE_TAG}\s*)*\]"
_LINE = re.compile(rf"\s|\Z|[\])}}⟩\"]|else\b|{_FIELD}|{_DECLARES}|import\s+(?:Lake|Lean|Std|Init)\b|"
                   rf"@\[{_LAKE_TAGS}")
# an attribute that is not one of Lake's, wherever it stands: a program of Lean's own reads it (`@[csimp]`, `@[implemented_by f]`)
_TAG = re.compile(rf"@\[(?!{_LAKE_TAGS})[^\]\n]*\]?")
_ASIDE = re.compile(r'"(?:[^"\\]|\\[\s\S])*"|--[^\n]*|/-(?:(?!/-|-/)[\s\S])*-/')
# a lakefile.lean with one of these, also inside a longer word (`#whereinfixl`), can have syntax of its own: then
# nothing after a list is certain
_SYNTAX = re.compile(r"notation|infix|prefix|postfix|macro|syntax|elab|_parser")
# with one of these a list may be read in another way: an instance, by its command, its attribute or its class (an argument of
# that class is one too, and `CoeFun` lets a list take arguments), and the commands that run a program
_READING = re.compile(r"instance|attribute|OfNat|Coe|NatCast|unif_hint|run_(?:cmd|meta|tac)|#eval|initialize")


def _plain_list(text: str, item: re.Pattern[str]) -> tuple[list[re.Match[str]], int] | None:
    """The items of ` := #[item, ...]` in a lakefile.lean, and where the list ends. Nothing if it is no such list, or if what
    follows might go on with it (`++ more`, `plus more`)."""
    def gap(k: int) -> int:
        m = _GAP.match(text, k)
        return m.end() if m else k
    start = re.compile(r"\s*:=\s*#\[").match(text)
    if start is None:
        return None
    items: list[re.Match[str]] = []
    k = gap(start.end())
    while m := item.match(text, k):
        items.append(m)
        k = gap(m.end())
        if not text.startswith(",", k):
            break
        k = gap(k + 1)
    if not text.startswith("]", k) or _NEXT.match(text, gap(k + 1)) is None:
        return None
    return items, k + 1


def _option_limit(name: str, value: object) -> list[str]:
    """The limit an option of a Lake file sets, if it is one. Options of linters only name the word."""
    name = re.sub("[«»`]", "", name).strip().removeprefix("weak.")
    return [_number(str(value))] if "maxHeartbeats" in name and not name.startswith("linter.") else []


def _arg_limits(args: Iterable[object]) -> list[str]:
    """The limits in arguments of `lean`: `-Dname=value`, in one string or two. Whatever else has the word, or names a file
    that holds options (`--setup`), has no number."""
    out: list[str] = []
    rest = iter(args)
    for a in rest:
        if a == "-D":
            a = f"-D{next(rest, '')}"
        if not isinstance(a, str) or a.startswith("--se"):
            out.append("?")
        elif m := re.fullmatch("-D([^=]*)=(.*)", a, re.S):
            out += _option_limit(m[1], m[2])
        elif "maxHeartbeats" in a:
            out.append("?")
    return out


def _toml_options(x: object, name: str = "") -> list[str]:
    """The limits in a `leanOptions` of a lakefile.toml: a table, whose tables are parts of a name, or a list of
    `{ name = .., value = .. }`."""
    if isinstance(x, dict):
        return [n for k, v in cast(Table, x).items() for n in _toml_options(v, f"{name}.{k}" if name else k)]
    if isinstance(x, list):
        if name:
            return _option_limit(name, "")
        rows = [cast(Table, y) if isinstance(y, dict) else {} for y in cast("list[object]", x)]
        return [n for y in rows for n in (_option_limit(str(y["name"]), y["value"]) if {"name", "value"} <= set(y) else ["?"])]
    return _option_limit(name, x) if name else ["?"]


def _toml_limits(x: object) -> list[str]:
    """The limits a lakefile.toml sets, in the package or in any of its targets."""
    if isinstance(x, list):
        return [n for y in cast("list[object]", x) for n in _toml_limits(y)]
    out: list[str] = []
    for k, v in cast(Table, x).items() if isinstance(x, dict) else ():
        out += (_toml_options(v) if k == "leanOptions" else _toml_limits(v) if k not in LAKE_ARGS else
                _arg_limits(cast("list[object]", v) if isinstance(v, list) else [None]))
    return out


def _odd_line(text: str) -> str:
    """The first line of a lakefile.lean that begins with something not on the list, or nothing. A string and a comment that are
    taken for each other can hide a line here, but no word of `_SYNTAX` or `_READING` and no attribute: those are looked for in the whole text."""
    bare = _ASIDE.sub(lambda m: '""' if m[0][0] == '"' else " ", text)
    return next((x[:40] for x in bare.split("\n") if _LINE.match(x) is None), "")


def _lean_lakefile(text: str) -> Read:
    """The limits a lakefile.lean sets. It is a program, so only what is written out counts as read: a field with a plain
    list. `lean` alone cannot elaborate it (the declarations of Lake are part of the program `lake`), so nobody says whether
    a word stands in a comment: there too it is refused, or counted."""
    found: list[Found] = []
    data, read_to = text.encode(), 0
    for h in raw_hits(text, LAKE_WORDS):
        if h.start < read_to:                   # inside a list that has been read
            continue
        if h.word == "maxHeartbeats":
            found.append(Found(h.word, h.line))
            continue
        after = data[h.stop:].decode()
        m = _plain_list(after, _OPTION if h.word == "leanOptions" else _ARG)
        own, reading, odd = _SYNTAX.search(text), _READING.search(text) or _TAG.search(text), _odd_line(text)
        if m is None or own or reading or odd:
            why = f"may go on after its list, since the file has the word `{own[0]}`" if own else \
                "is not given a plain list" if m is None else \
                f"may be read in another way, since the file has `{reading[0]}`" if reading else \
                f"may be read in another way, since a line begins with `{odd}`, which is no declaration known to be harmless"
            return Read(refused=f"line {h.line}: `{h.word}` {why}, so a heartbeat limit cannot be ruled out")
        items, end = m
        read_to = h.stop + len(after[:end].encode())
        numbers = _arg_limits(x[1] for x in items) if h.word in LAKE_ARGS else \
            [n for x in items for n in _option_limit(x[1] or x[3], x[2] or x[4])]
        found += [Found("maxHeartbeats", h.line, n) for n in numbers]
    return Read(found=found)


def lakefile_reads(host: Path | None) -> dict[Path, Read]:
    """The heartbeat limits each Lake file of the project sets for what it builds, as if they were words of a source."""
    out: dict[Path, Read] = {}
    for p in (host / "lakefile.toml", host / "lakefile.lean") if host is not None else ():
        if not p.is_file():
            continue
        try:
            text = source(p).replace("\r\n", "\n")
            out[p] = _lean_lakefile(text) if p.suffix == ".lean" else \
                Read(found=[Found("maxHeartbeats", 0, n) for n in _toml_limits(toml_loads(text))])
        except (OSError, UnicodeDecodeError, TOMLDecodeError) as e:
            out[p] = Read(refused=f"it does not parse ({e})")
    return out


def heartbeat_findings(files: list[Path], root: Path, ceiling: int, host: Path | None = None,
                       lean: Lean = by_lean) -> tuple[list[str], list[str]]:
    """(failures, notes) for the heartbeat rule over these Lean files. A failure starts with its rule name. `host`: the
    Lake project in which Lean reads a file that has one of the words; without one such a file is refused. Its Lake file
    is held to the rule too."""
    fails: list[str] = []
    texts: dict[Path, str] = {}
    notes: list[str] = []
    for p in files:
        try:
            texts[p] = source(p)
        except (OSError, UnicodeDecodeError) as e:
            fails.append(f"heartbeats-bad-sidecar: {p}: unreadable ({e})")
    for p, read in (read_all(texts, LIMITS, host, lean) | lakefile_reads(host)).items():
        before = len(fails)
        where = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        if read.refused:
            fails.append(f"heartbeats-unreadable: {refusal(where, read)}")
            continue
        used = limits_set(read.found)
        side = p.with_name(p.stem + ".meta.toml")
        declared: int | None = None
        gen: object = None
        if side.exists():
            try:
                meta = toml_loads(side.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, TOMLDecodeError) as e:
                fails.append(f"heartbeats-bad-sidecar: {where}: sidecar {side.name} does not parse ({e})")
                continue
            gen = meta.get("generated_by")
            if "max_heartbeats" in meta:
                d = meta["max_heartbeats"]
                if not isinstance(d, int) or isinstance(d, bool) or d < 0:
                    fails.append(f"heartbeats-bad-sidecar: {where}: max_heartbeats must be a positive integer, "
                                 f"got {d!r}")
                    continue
                declared = d
        if declared is not None:
            if not (isinstance(gen, str) and gen and (root / gen).is_file()):
                fails.append(f"heartbeats-not-generated: {where}: a raise is allowed only in a generated "
                             f"certificate; the sidecar names no existing generator (generated_by = {gen!r})")
            if declared == 0 or declared > ceiling:
                what = "0 lifts the limit entirely and" if declared == 0 else "it"
                fails.append(f"heartbeats-above-ceiling: {where}: declared max_heartbeats = {declared}; {what} "
                             f"exceeds the policy ceiling {ceiling}")
        for v in used:
            if declared is None:
                fails.append(f"heartbeats-undeclared: {where}: set_option maxHeartbeats {v} is not declared in a "
                             f"sidecar {side.name} (max_heartbeats)")
                continue
            if not v.isdigit() or int(v) != declared:
                fails.append(f"heartbeats-mismatch: {where}: set_option maxHeartbeats {v} differs from the "
                             f"declared max_heartbeats = {declared}")
            elif int(v) == 0 or int(v) > ceiling:
                fails.append(f"heartbeats-above-ceiling: {where}: set_option maxHeartbeats {v} exceeds the "
                             f"policy ceiling {ceiling}")
        if used and declared is not None and len(fails) == before:
            notes.append(f"heartbeat raise: {where} max_heartbeats = {declared} (ceiling {ceiling}, "
                         f"generated by {gen})")
    return fails, notes


def load_cert_globs(path: Path = HEARTBEAT_POLICY) -> list[str]:
    """`[emitted] cert_globs` of the policy: the certificate JSON files whose emitted source G2 scans."""
    try:
        pol = toml_loads(path.read_text())
    except (OSError, TOMLDecodeError) as e:
        raise GateError(f"heartbeat policy {path}: {e}") from e
    em: object = pol.get("emitted")
    globs: object = cast("dict[str, object]", em).get("cert_globs") if isinstance(em, dict) else None
    items = cast("list[object]", globs) if isinstance(globs, list) else []
    if not (items and all(isinstance(g, str) and g for g in items)):
        raise GateError(f"heartbeat policy {path}: [emitted] cert_globs must be a non-empty list of globs")
    return [str(g) for g in items]


def emitted_host(root: Path) -> Path:
    """The Lake project an emitted source is read in: the checkout's own, or this one's for a folder without a project."""
    return root / "lean" if (root / "lean" / "lakefile.toml").is_file() else CUSTODES / "lean"


EmitFn = Callable[[object, Optional[int], str, Optional[int]], Tuple[str, str]]


def emitted_heartbeat_findings(certs: list[Path], root: Path, ceiling: int, emit_fn: EmitFn,
                               band_fn: Callable[[Any], Optional[int]], lean: Lean = by_lean) -> tuple[list[str], list[str]]:
    """(failures, notes) for the heartbeat rule over the source `emit_fn` writes for each certificate, judged
    against the certificate's own sidecar. A failure starts with its rule name."""
    from custodes_cert import schema          # after `checkout_emitter`: a fixture puts a package of its own first
    bad: list[str] = []
    seen: list[str] = []
    sources: dict[Path, tuple[str, int | None]] = {}
    for p in certs:
        where = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        side = p.with_name(p.name[: -len(".json")] + ".meta.toml") if p.name.endswith(".json") else \
            p.with_name(p.stem + ".meta.toml")
        declared: int | None = None
        if side.exists():
            try:
                meta = toml_loads(side.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, TOMLDecodeError) as e:
                bad.append(f"heartbeats-bad-sidecar: {where}: sidecar {side.name} does not parse ({e})")
                continue
            if "max_heartbeats" in meta:
                d = meta["max_heartbeats"]
                if not isinstance(d, int) or isinstance(d, bool) or d < 0:
                    bad.append(f"heartbeats-bad-sidecar: {where}: max_heartbeats must be a positive integer, "
                               f"got {d!r}")
                    continue
                if d == 0 or d > ceiling:
                    what = "0 lifts the limit entirely and" if d == 0 else "it"
                    bad.append(f"heartbeats-above-ceiling: {where}: declared max_heartbeats = {d}; {what} "
                               f"exceeds the policy ceiling {ceiling}")
                    continue
                declared = d
        try:
            cert: Any = schema.loads(p.read_text(encoding="utf-8"))
            src, _ = emit_fn(cert, band_fn(cert), "auto", declared)
        except Exception as e:   # anything the emitter refuses leaves no source to judge
            bad.append(f"heartbeats-unemittable: {where}: {type(e).__name__}: {e}")
            continue
        sources[p] = src, declared
    # all at once, so that Lean reads several of them at a time
    reads = read_all({p: src for p, (src, _) in sources.items()}, LIMITS, emitted_host(root), lean)
    for p, (_, declared) in sources.items():
        read = reads[p]
        where = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        side = p.with_name(p.stem + ".meta.toml")
        if read.refused:
            bad.append(f"heartbeats-unreadable: {refusal(where, read)}")
            continue
        used = limits_set(read.found)
        for v in used:
            if declared is None:
                bad.append(f"heartbeats-undeclared: {where}: the emitted source sets maxHeartbeats {v}; the "
                           f"sidecar {side.name} declares no max_heartbeats")
            elif not v.isdigit() or int(v) != declared:
                bad.append(f"heartbeats-mismatch: {where}: the emitted source sets maxHeartbeats {v}; the "
                           f"sidecar declares {declared}")
            if v.isdigit() and (int(v) == 0 or int(v) > ceiling):
                bad.append(f"heartbeats-above-ceiling: {where}: the emitted source sets maxHeartbeats {v}; the "
                           f"policy ceiling is {ceiling} and 0 lifts the limit entirely")
        if declared is not None and str(declared) not in used:
            bad.append(f"heartbeats-mismatch: {where}: the sidecar declares max_heartbeats = {declared}; the "
                       f"emitted source does not set it")
        elif declared is not None:
            seen.append(f"heartbeat raise: {where} max_heartbeats = {declared} (ceiling {ceiling}, emitted)")
    return bad, seen


def emitted_certs(root: Path, globs: list[str]) -> list[Path]:
    return sorted({p for g in globs for p in root.glob(g) if p.is_file()})


def checkout_emitter(root: Path) -> tuple[EmitFn, Callable[[Any], Optional[int]]] | None:
    """custodes_cert.emit.emit and run.auto_band of the checkout at `root`, or None when it has no emitter."""
    if not (root / "python" / "custodes_cert" / "emit.py").is_file():
        return None
    sys.path.insert(0, str(root / "python"))
    from custodes_cert import emit, run
    return emit.emit, run.auto_band


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G2")
    lean = t.lean()
    mode: str = lean.get("mode", "project")
    total_decls = total_thms = 0

    ceiling = load_heartbeat_policy()
    hb_fails, hb_notes = heartbeat_findings(all_lean_files(t), t.root, ceiling, host_of(t.root, lean))
    for f in hb_fails:
        rep.fail(f)
    for nline in hb_notes:
        rep.note(nline)
    em = checkout_emitter(t.root)
    if em is not None:
        certs = emitted_certs(t.root, load_cert_globs())
        if not certs:
            rep.fail("heartbeats-unemittable: [emitted] cert_globs match no certificate in the checkout")
        e_fails, e_notes = emitted_heartbeat_findings(certs, t.root, ceiling, em[0], em[1])
        for f in e_fails:
            rep.fail(f)
        for nline in e_notes:
            rep.note(nline)
        rep.note(f"heartbeat rule over emitted certificates: {len(certs)} certificates, {len(e_fails)} refused")

    res = run_audit(t)
    where = "project" if mode == "project" else "fixture"
    if audit_ok(rep, res, where):
        check_decls(rep, res["decls"], where)
        total_decls += len(res["decls"])
        total_thms += sum(d["kind"] == "theorem" for d in res["decls"])

    if mode == "project":
        proj = t.root / lean["project"]
        mods = lib_modules(t)
        seen: set[str] = set(res["modules"])
        for m, p in mods.items():
            if m not in seen:
                rep.fail(f"unbuilt: {p.relative_to(t.root)} is in library dir but module {m} "
                         f"is not imported by its library root")
        standalone: list[Path] = glob_files(t.root, lean.get("standalone", []))
        # templates: metaprogram fragments spliced into generated files; declared, never built alone
        templates = set(glob_files(t.root, lean.get("templates", [])))
        if templates:
            rep.note(f"declared templates (not built standalone): "
                     f"{sorted(str(p.relative_to(t.root)) for p in templates)}")
        known = set(mods.values()) | set(standalone) | templates
        for p in all_lean_files(t):
            if p not in known:
                rep.fail(f"orphan: {p.relative_to(t.root)} belongs to no library and is not "
                         f"declared standalone; it is never built")

        def one(p: Path) -> tuple[Path, Table | None, GateError | None]:
            try:
                return p, run_audit_file([p], proj), None
            except GateError as e:
                return p, None, e
        with ThreadPoolExecutor(max_workers=4) as ex:
            for p, r, err in ex.map(one, standalone):
                w = str(p.relative_to(t.root))
                if err is not None or r is None:   # one() gives exactly one of r and err
                    rep.fail(f"{w}: {err}")
                    continue
                if audit_ok(rep, r, w):
                    check_decls(rep, r["decls"], w)
                    total_decls += len(r["decls"])
                    total_thms += sum(d["kind"] == "theorem" for d in r["decls"])
        rep.note(f"library modules: {len(mods)}; standalone files: {len(standalone)}")

    t.refuse_empty(rep, "declarations", total_decls, "no declaration was audited")
    rep.note(f"audited {total_decls} declarations, of which {total_thms} theorems; "
             f"allowed axioms {sorted(ALLOWED_AXIOMS)}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G2", gate)
