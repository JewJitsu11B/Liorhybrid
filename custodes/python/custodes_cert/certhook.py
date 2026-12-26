"""Claude Code hooks that name what was made and is not stored (ruling R040). A reminder, never the mechanism: an
accepted tool certificate is stored by the command that accepts it, a Lean module by `certstore module`.

    python -m custodes_cert.certhook start | post | stop [--root DIR]... [--state DIR]      (hook input on stdin)

start  SessionStart: notes what is already missing, so that only later work counts as new. It comes again after a resume and a
       compaction: what is newer than the session's first record is new then, too.
post   PostToolUse and PostToolUseFailure of Bash and PowerShell. The command only decides whether to look; what is said
       comes from certstore.missing. Text in quotes that no shell runs is not a command.
stop   Stop: blocks once per new item that is not stored, and never twice in one turn: a turn that a Stop hook already
       continues may end, the user is told, and the end of the next turn asks. What another session builds in the same
       checkout counts as new too; no build says whose it is.

No hook starts Lean or a kernel, stores anything or signs anything. A hook that cannot decide says so in one line and
lets the work go on. The session's notes lie in `sessions/` of the Alexandria store, or in --state. Hooks do not run
outside Claude Code, nor in every cloud session; `certstore missing` is the check for those."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from . import api, certstore, schema

LEAN = frozenset({"lake", "lean", "leanc"})
SHELLS = frozenset({"bash", "sh", "zsh", "dash", "powershell", "pwsh", "cmd"})
WRAPPERS = frozenset({"env", "time", "timeout", "nice", "ionice", "nohup", "sudo", "command", "exec", "xargs", "stdbuf",
                      "systemd-run", "wsl", "setsid", "flock", "eval", "timed.sh", "uv", "elan", "parallel", "su", "tmux",
                      "screen"})
QUOTED = frozenset({"eval", "parallel", "su", "tmux", "screen"})      # these run a quoted argument as a command
KEYWORDS = frozenset({"if", "then", "else", "elif", "while", "until", "do", "!", "&", ".", "source"})
MAKERS = re.compile(r"custodes_cert[./](?:run|api|workspace|lemmacert|certbatch|certstore)\b|\bcustodiet\b")
IN_SCRIPT = re.compile(rf"(?<![\w.-])(?:lake|leanc?)(?![\w.-])|{MAKERS.pattern}")
_SUBST = re.compile(r"(?<!\\)\$\(((?:[^()]|\([^()]*\))*)\)|(?<!\\)`([^`]*)`")
_TO_SHELL = re.compile(r"\|&?\s*(?:sudo\s+)?(?:/\S*/)?(?:ba|z|da)?sh(?:\s+-s?)?\s*(?:$|[;&|\n)])")
_CALLS = re.compile(r"subprocess|os\.(?:system|exec|spawn)|popen", re.I)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1")
LIMIT = 8
Doc = dict[str, Any]


# ------------------------------------------------------------------ reading a command

def local_path(text: str) -> Path:
    """A path as this system spells it: T:/x and /mnt/t/x, \\\\wsl.localhost\\Ubuntu\\x and /x name the same file."""
    s = text.replace("\\", "/")
    m = re.match(r"//(?:wsl\.localhost|wsl\$)/([^/]+)(/.*)?$", s, re.I)
    if os.name == "nt":
        g = re.match(r"/(?:mnt/)?([a-zA-Z])(/.*)?$", s)
        return Path(f"{g.group(1)}:{g.group(2) or '/'}" if g else s)
    if m:
        return Path(m.group(2) or "/")
    d = re.match(r"([a-zA-Z]):(/.*)?$", s)
    if d:
        return Path(f"/mnt/{d.group(1).lower()}{d.group(2) or '/'}")
    return Path(s).expanduser()


def split(command: str) -> list[list[tuple[str, bool]]]:
    """The simple commands of a shell line, each as (word, quoted), and those in `$(...)` inside double quotes. A
    here-document's text is left out."""
    out: list[list[tuple[str, bool]]] = [[]]
    inner: list[list[tuple[str, bool]]] = []
    word, quoted, open_ = "", False, False
    i, n = 0, len(command)
    skip: list[str] = []

    def end() -> None:
        nonlocal word, quoted, open_
        if open_:
            out[-1].append((word, quoted))
        word, quoted, open_ = "", False, False

    while i < n:
        c = command[i]
        if c == "\n" and skip:
            end()
            body = command[i + 1:]
            for tag in skip:
                m = re.search(rf"^[ \t]*{re.escape(tag)}[ \t]*$", body, re.M)
                body = body[m.end():] if m else ""
            skip = []
            out.append([])
            command, i, n = body, 0, len(body)
            continue
        if c in "'\"":
            j = i + 1
            while j < n and command[j] != c:
                j += 2 if c == '"' and command[j] == "\\" else 1
            if c == '"':
                for m in _SUBST.finditer(command[i + 1:j]):
                    inner += split(m.group(1) or m.group(2) or "")
            word, quoted, open_ = word + command[i + 1:j], True, True
            i = j + 1
        elif c == "\\" and i + 1 < n:
            if command[i + 1] != "\n":
                word, open_ = word + (command[i:i + 2] if command[i + 1].isalnum() else command[i + 1]), True
            i += 2
        elif c == "<" and (h := _HEREDOC.match(command, i)) and not command.startswith("<<<", i):
            skip.append(h.group(2))
            i = h.end()
        elif c == "#" and not open_:
            j = command.find("\n", i)
            i = n if j < 0 else j
        elif c in ";|&\n()`{}" or (c == "$" and command.startswith("$(", i)):
            if c in "{}" and open_:         # ${x} and a{b,c} are parts of a word
                word += c
                i += 1
                continue
            end()
            out.append([])
            i += 1
        elif c.isspace():
            end()
            i += 1
        else:
            word, open_ = word + c, True
            i += 1
    end()
    return [w for w in out + inner if w]


def _base(word: str) -> str:
    b = word.replace("\\", "/").rsplit("/", 1)[-1]
    return b[:-4].lower() if b.lower().endswith(".exe") else b


def heredocs(command: str) -> list[str]:
    """The text of here-documents that a shell reads."""
    out: list[str] = []
    for m in _HEREDOC.finditer(command):
        line = command[command.rfind("\n", 0, m.start()) + 1:m.start()]
        words = [_base(w) for s in split(line)[-1:] for w, _ in s]
        body = re.search(rf"\n(.*?)^[ \t]*{re.escape(m.group(2))}[ \t]*$", command[m.end():], re.M | re.S)
        if body and any(w in SHELLS or w == "wsl" for w in words):
            out.append(body.group(1))
    return out


def script_texts(words: list[str], cwd: Path) -> list[str]:
    """The text of the script files (and the Makefile) among the words of a command, as far as they can be read."""
    out: list[str] = []
    for w in words:
        if w.endswith((".sh", ".py", ".ps1")) or _base(w) == "make":
            p = cwd / ("Makefile" if _base(w) == "make" else local_path(w))
            try:
                if p.is_file() and p.stat().st_size < 1 << 20:
                    out.append(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    return out


def makes(command: str, cwd: Path, depth: int = 0) -> bool:
    """Whether a command may build Lean or run a certificate: worth a look at what is missing."""
    if depth > 3:
        return False
    commands = split(command)
    commands += [ws[i + 1:] for ws in commands for i, (w, _) in enumerate(ws) if w in ("-exec", "-execdir", "-ok")]
    piped = _TO_SHELL.search(command) is not None       # `echo 'lake build' | bash`, `cat b.sh | sh`
    for words in commands:
        ws = [w for w in words if not (re.fullmatch(r"\w+=.*", w[0], re.S) or w[0] in KEYWORDS)]
        if not ws:
            continue
        head = _base(ws[0][0])
        if head in LEAN or head == "custodiet":
            return True
        carries = head in WRAPPERS or head in SHELLS or head.endswith(".sh")
        if carries and any(_base(w) in LEAN | {"custodiet"} and not q for w, q in ws[1:]):
            return True
        python = next((i for i, (w, _) in enumerate(ws) if re.fullmatch(r"python[\d.]*t?", _base(w))), None)
        if python is not None and (python == 0 or carries) \
                and any(MAKERS.search(w) and " " not in w for w, _ in ws[python + 1:]):
            return True
        if piped and head in ("echo", "printf") and any(q and makes(w, cwd, depth + 1) for w, q in ws[1:]):
            return True
        if python is not None and any(a == "-c" and _CALLS.search(b) and IN_SCRIPT.search(b)
                                      for (a, _), (b, _) in zip(ws[python + 1:], ws[python + 2:])):
            return True
        if carries and (head in QUOTED or any(_base(w) in SHELLS for w, _ in ws)) \
                and any(q and re.search(r"\s", w) and makes(w, cwd, depth + 1) for w, q in ws[1:]):
            return True
        run_by = [w for w, _ in ws] if carries or python == 0 or head == "make" or piped else [ws[0][0]]
        if any(IN_SCRIPT.search(t) for t in script_texts(run_by, cwd)):
            return True
    return any(makes(t, cwd, depth + 1) for t in heredocs(command))


# ------------------------------------------------------------------ the session's notes

def state_file(session: str, state: Path | None) -> Path:
    d = state if state is not None else certstore.folder().parent / "sessions"
    d = d.expanduser().resolve()
    if api.WINDOWS and d.drive.upper() == "C:":
        raise certstore.StoreError(f"the session notes would lie on drive C ({d}); set CUSTODES_ALEXANDRIA")
    return d / f"{hashlib.sha256(session.encode()).hexdigest()[:32]}.json"


def load(p: Path) -> Doc:
    try:
        o: object = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        o = {}
    except ValueError:
        o = {}
    d: Doc = o if schema.is_obj(o) else {}

    def ids(v: object) -> list[str]:        # a file of another shape is no notes, and must not stop every later answer
        return [str(x) for x in v] if schema.is_list(v) else []
    base: object = d.get("baseline")
    return {"baseline": {str(k): ids(v) for k, v in base.items() if schema.is_list(v)} if schema.is_obj(base) else {},
            "blocked": ids(d.get("blocked")), "told": ids(d.get("told"))}


def save(p: Path, st: Doc) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def session_began(data: Doc) -> float | None:
    """The first time in the session's transcript, as seconds; None if it cannot be read."""
    try:
        with open(local_path(str(data["transcript_path"])), encoding="utf-8", errors="replace") as fh:
            for _, line in zip(range(50), fh):
                m = re.search(r'"timestamp"\s*:\s*"([^"]+)"', line)
                if m:
                    return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp()
    except (OSError, KeyError, ValueError):
        pass
    return None


def new_items(items: list[certstore.Item], root: Path, st: Doc, data: Doc) -> list[certstore.Item]:
    """The items made since this session began. A folder first seen now gets its baseline here: what is older than the
    session, or everything if the session's start is not known."""
    base: Doc = st["baseline"]
    if str(root) not in base:
        began = session_began(data)
        base[str(root)] = [i.id for i in items if began is None or i.mtime < began]
    old = set(base[str(root)])
    return [i for i in items if i.id not in old]


# ------------------------------------------------------------------ the three hooks

def look(roots: list[Path], st: Doc, data: Doc) -> tuple[list[certstore.Item], list[certstore.Item]]:
    """(made since this session began, older) of what is missing in `roots`, each item once."""
    cloud = os.environ.get("CLAUDE_CODE_REMOTE") == "true"
    new: dict[str, certstore.Item] = {}
    old: dict[str, certstore.Item] = {}
    seen = certstore.Seen()         # the checkouts share one store
    for r in roots:
        items = certstore.missing([r], cloud=cloud, seen=seen)
        fresh = {i.id for i in new_items(items, r, st, data)}
        for i in items:
            (new if i.id in fresh else old)[i.id] = i
    return list(new.values()), [i for k, i in old.items() if k not in new]


def answer(mode: str, data: Doc, roots: list[Path], state: Path | None) -> Doc | None:
    if mode == "post":          # most commands end here, before the notes are touched
        ti: object = data.get("tool_input")
        command = str(ti.get("command", "")) if schema.is_obj(ti) else ""
        if not makes(command, local_path(str(data.get("cwd") or "."))):
            return None
    sf = state_file(str(data.get("session_id", "unknown")), state)
    st = load(sf)
    if mode == "start":
        cloud = os.environ.get("CLAUDE_CODE_REMOTE") == "true"
        seen = certstore.Seen()
        for r in roots:
            new_items(certstore.missing([r], cloud=cloud, seen=seen), r, st, data)     # sets the baseline of a folder without one
        save(sf, st)
        return None
    if mode == "post":
        new, old = look(roots, st, data)
        lines = certstore.report(new, LIMIT)
        untold = [i for i in old if i.state == "not stored" and i.id not in st["told"]]
        if untold:
            st["told"] += [i.id for i in untold]
            lines.append(f"Also not stored, and older than this session or of unknown age: {len(untold)} item(s), e.g. "
                         f"{untold[0].kind} {untold[0].name}\n    {untold[0].command}")
        with contextlib.suppress(OSError):      # without notes the older ones are named again
            save(sf, st)
        if not lines:
            return None
        text = "CERTIFICATES (R040): made and not stored. Stored certificates are unsigned.\n" + "\n".join(lines)
        return {"hookSpecificOutput": {"hookEventName": str(data.get("hook_event_name") or "PostToolUse"),
                                       "additionalContext": text}}
    new, _ = look(roots, st, data)
    due = [i for i in new if i.state in ("not stored", certstore.LOCAL) and i.id not in st["blocked"]]
    again = bool(data.get("stop_hook_active"))      # a Stop hook has already continued this turn
    if not again:
        st["blocked"] += [i.id for i in due]
    asked = "once per item"
    try:
        save(sf, st)
    except OSError as e:    # nothing is remembered then
        asked = f"at the end of each turn, because the notes of this hook cannot be written ({e})"
    if not due:
        return None
    if again:               # each file of a build that goes on is a new item, so blocking here could hold the turn for ever
        return {"systemMessage": f"certificate hook: {len(due)} more item(s) not stored, or not kept, e.g. {due[0].kind} "
                                 f"{due[0].name}; asked for at the end of the next turn"}
    return {"decision": "block", "reason": "CERTIFICATES (R040): new since this session began and not stored, or not kept. "
            f"Store them, or say why not; this is asked {asked}.\n" + "\n".join(certstore.report(due, LIMIT))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.certhook", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("mode", choices=["start", "post", "stop"])
    ap.add_argument("--root", type=Path, action="append", help="a checkout (default: the one this file lies in)")
    ap.add_argument("--state", type=Path, help="folder of the session notes")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    try:
        raw: object = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}")
        data: Doc = raw if schema.is_obj(raw) else {}
        roots = [r.expanduser().resolve() for r in a.root or [Path(__file__).resolve().parents[3]]]
        out = answer(a.mode, data, roots, a.state)
    except Exception as e:  # noqa: BLE001 - a hook never stops the work because of its own fault
        out = {"systemMessage": f"certificate hook ({a.mode}): could not decide after {time.monotonic() - t0:.1f} s: "
                                f"{type(e).__name__}: {e}"}
    if out is not None:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
