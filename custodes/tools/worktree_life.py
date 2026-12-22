#!/usr/bin/env python3
"""Worktree lifecycle: every worktree of this repository moves through five states, and each transition is one
line of an append-only, hash-chained registry outside any checkout (standard library only).

    provisioned   authorized and allocated: diskguard passed, the worktree created, Lean packages hard-linked
    active        assigned to an agent or task
    completed     work committed and pushed (no uncommitted tracked change, the branch on its remote)
    retired       PR merged, or abandoned with a reason; untracked files, uncommitted changes and unpushed
                  commits inventoried, and refused unless --accept-loss records that inventory
    reclaimed     removed with an owner authorization recorded, and the bytes recovered recorded

    worktree_life.py provision PATH BRANCH --task T [--owner O] [--pr N] [--from REF] [--need-gb N]
                                                    [--packages-from CHECKOUT] [--no-lean]
    worktree_life.py activate PATH [--owner O] [--task T] [--pr N] [--reason R] [--load-bearing REASON|none]
    worktree_life.py complete PATH [--pr N] [--reason R]
    worktree_life.py retire PATH [--abandon REASON] [--accept-loss]
    worktree_life.py reclaim PATH (--authorize OWNER:TOKEN | --dry-run)
    worktree_life.py status [--sizes] [--json]
    worktree_life.py backfill [--markdown FILE] [--json FILE] [--stale-days N]
    worktree_life.py verify
    (every command takes --repo P, a path inside the checkout, and --registry FILE)

The registry is ~/.cache/custodes/worktrees/registry.jsonl (CUSTODES_WORKTREE_REGISTRY overrides it). One canonical
JSON object per line: schema, time (UTC; every display is Arizona time, MST), state, path, branch, head, owner, task,
pr, bytes, bytes_exclusive, reason, and per state its evidence (inventory, accept_loss, authorization,
bytes_recovered). `prev` is the previous line's sha256 (64 zeros for the first) and `sha256` is over the line without
that key, the scheme of the override log (custodes_cert.overrides): an edited line no longer matches its own sha256,
a deleted, inserted or reordered line breaks the next line's prev. Every command that appends verifies the whole
chain first and refuses to append to a broken one. Deleting the last line is not detectable from the chain alone.

A worktree with no registry line (one made before this tool) is "unregistered"; activate, complete and retire adopt
it (the line carries adopted = true). provision refuses when diskguard holds (CUSTODES_DISKGUARD names the script,
default /mnt/t/tmp/claude/diskguard.sh; when it is absent a built-in check wants NEED + 50 GB free on the target's
file system) and records a draft incident (E-RES) as git_maint does. The Lean packages of the new worktree are a
hard-linked copy of the source checkout's custodes/lean/.lake/packages (cp -al), or, when that folder is a symbolic
link (a shared packages folder), the same link; build and config are copied (cp -a).

reclaim needs a retired line AND --authorize OWNER:TOKEN, where TOKEN is the first 12 hex digits of that retired
line's sha256 (printed by retire and status). The token is not a secret: it binds the owner's go-ahead to one
specific retirement and records who gave it. The standing rule that only the owner authorizes a reclaim is the
control; the token makes each authorization explicit and auditable. Before removing, reclaim re-reads the worktree
and refuses when its HEAD or inventory changed since retirement. --dry-run reports what reclaim would do and the
bytes it would recover, and changes nothing.

Bytes are disk blocks of every inode under the worktree, each inode counted once ("bytes"), and the part freed by
removing that worktree alone ("bytes_exclusive": inodes whose every hard link lies inside it). Hard-linked Lean
packages are shared, so they count in bytes but not in bytes_exclusive until the last worktree linking them goes.

Load-bearing worktrees: retire and reclaim refuse a worktree that a path outside the repository points into (an
interpreter's .pth or .egg-link file, or an editable install's direct_url.json, under the globs of
CUSTODES_WT_REF_GLOBS, default ~/.venvs/*, ~/miniforge3 and ~/.venv* site-packages), or whose registry record carries
a load_bearing reason (activate --load-bearing REASON). A shared venv importing a package from a worktree breaks
when that worktree goes; the dependency has to move first. backfill proposes such worktrees as "load-bearing (keep)".

git's own "prunable" (git worktree list) means stale administrative metadata: the directory is already gone, and
pruning it frees nothing on disk. backfill reports those separately from reclaimable bytes. backfill and status are
read-only; backfill writes only the files it is given."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import fcntl
import getpass
import json
import glob
import os
import re
import shutil
import stat
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

HERE = Path(__file__).resolve().parent                  # custodes/tools
sys.path.insert(0, str(HERE.parent))
from tools import git_maint as gm  # noqa: E402  (this checkout's git_maint: worktrees, PR index, incidents)

SCHEMA = "custodes.worktree/1"
STATES = ("provisioned", "active", "completed", "retired", "reclaimed")
ALLOWED: dict[str, tuple[str | None, ...]] = {       # state -> the states it may follow (None: unregistered)
    "provisioned": (None, "reclaimed"),
    "active": (None, "provisioned", "completed"),
    "completed": (None, "provisioned", "active"),
    "retired": (None, "provisioned", "active", "completed"),
    "reclaimed": ("retired",),
}
GENESIS = "0" * 64
LEAN_REL = "custodes/lean/.lake"
DISKGUARD_DEFAULT = "/mnt/t/tmp/claude/diskguard.sh"
DEFAULT_NEED_GB = 10
BUILTIN_RESERVE_GB = 50
DEFAULT_STALE_DAYS = 2
TOKEN_LEN = 12
LIST_CAP = 200
MST = _dt.timezone(_dt.timedelta(hours=-7), "MST")   # Arizona local time, no daylight saving
GB = 1024 ** 3
JsonObj = dict[str, object]
REF_GLOBS_DEFAULT = ("~/.venvs/*/lib/python*/site-packages/*.pth", "~/.venvs/*/lib/python*/site-packages/*.egg-link",
                     "~/.venvs/*/lib/python*/site-packages/*.dist-info/direct_url.json",
                     "~/miniforge3/lib/python*/site-packages/*.pth", "~/.venv*/lib/python*/site-packages/*.pth")
ABS_PATH_RE = re.compile(r"(?:file://)?(/[^\s\"'`,;()<>]+)")


class Refused(Exception):
    """A transition whose precondition does not hold: exit 1, nothing changed."""


# ------------------------------------------------------------------------------------------------ time

def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def iso_utc(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: object) -> _dt.datetime | None:
    if not isinstance(s, str):
        return None
    try:
        return _dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
    except ValueError:
        return None


def mst(t: _dt.datetime | None) -> str:
    return t.astimezone(MST).strftime("%Y-%m-%d %H:%M MST") if t else "n/a"


def span(seconds: float) -> str:
    s = max(0.0, seconds)
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"


def gb(n: int) -> str:
    return f"{n / GB:.2f}"


# -------------------------------------------------------------------------------------------- registry

def registry_path(override: str | None = None) -> Path:
    env = override or os.environ.get("CUSTODES_WORKTREE_REGISTRY")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "worktrees" / "registry.jsonl"


def canonical(obj: Mapping[str, object]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(line: Mapping[str, object]) -> str:
    return gm.sha256(canonical({k: v for k, v in line.items() if k != "sha256"}).encode())


def read_registry(p: Path) -> tuple[list[JsonObj], list[str]]:
    """(lines, problems). A problem is a line that is not a JSON object of this schema, or a break in the chain."""
    if not p.exists():
        return [], []
    lines: list[JsonObj] = []
    probs: list[str] = []
    prev: object = GENESIS
    for n, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            probs.append(f"registry line {n} is blank")
            continue
        try:
            d: object = json.loads(raw)
        except ValueError:
            probs.append(f"registry line {n} is not JSON")
            continue
        if not isinstance(d, dict):
            probs.append(f"registry line {n} is not an object")
            continue
        obj = cast("JsonObj", d)
        if obj.get("schema") != SCHEMA:
            probs.append(f"registry line {n}: schema {obj.get('schema')!r}, expected {SCHEMA!r}")
        if obj.get("state") not in STATES:
            probs.append(f"registry line {n}: unknown state {obj.get('state')!r}")
        if obj.get("sha256") != digest(obj):
            probs.append(f"registry line {n} does not match its own sha256 (line edited)")
        if obj.get("prev") != prev:
            probs.append(f"registry line {n}: prev does not match the line before it "
                         "(a line was deleted, inserted or reordered)")
        prev = obj.get("sha256", "")
        lines.append(obj)
    return lines, probs


@contextmanager
def _locked(p: Path) -> Generator[None, None, None]:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_name(p.name + ".lock"), "a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def key(path: Path | str) -> str:
    return str(Path(path).expanduser().resolve())


def latest(lines: Sequence[Mapping[str, object]], path: str) -> JsonObj | None:
    for d in reversed(lines):
        if d.get("path") == path:
            return dict(d)
    return None


def state_of(rec: Mapping[str, object] | None) -> str | None:
    return None if rec is None else str(rec.get("state"))


def token_of(rec: Mapping[str, object]) -> str:
    return str(rec.get("sha256", ""))[:TOKEN_LEN]


def check_transition(lines: Sequence[Mapping[str, object]], path: str, state: str) -> JsonObj | None:
    cur = latest(lines, path)
    if state_of(cur) not in ALLOWED[state]:
        raise Refused(f"{path} is {state_of(cur) or 'unregistered'}; {state} may follow only "
                      + ", ".join(s or "unregistered" for s in ALLOWED[state]))
    return cur


def append(reg: Path, state: str, fields: Mapping[str, object]) -> JsonObj:
    """Append one transition after verifying the chain and the transition again under the lock."""
    with _locked(reg):
        lines, probs = read_registry(reg)
        if probs:
            raise Refused("registry chain broken, nothing recorded: " + "; ".join(probs[:5]))
        path = str(fields["path"])
        cur = check_transition(lines, path, state)
        line: JsonObj = {"schema": SCHEMA, "time": iso_utc(utc_now()), "state": state,
                         **{k: v for k, v in fields.items() if v is not None}}
        if cur is None and state != "provisioned":
            line["adopted"] = True
        line["prev"] = lines[-1].get("sha256", GENESIS) if lines else GENESIS
        line["sha256"] = digest(line)
        with open(reg, "a", encoding="utf-8") as fh:
            fh.write(canonical(line) + "\n")
    return line


def load_checked(reg: Path) -> list[JsonObj]:
    lines, probs = read_registry(reg)
    if probs:
        raise Refused("registry chain broken: " + "; ".join(probs[:5]))
    return lines


# ------------------------------------------------------------------------------------------- inventory

@dataclass
class Inventory:
    dirty: list[str] = field(default_factory=list[str])        # uncommitted changes to tracked files
    untracked: list[str] = field(default_factory=list[str])    # untracked, not ignored
    unpushed: list[str] = field(default_factory=list[str])     # "sha subject" of commits on no remote

    def empty(self) -> bool:
        return not (self.dirty or self.untracked or self.unpushed)

    def digest(self) -> str:
        return gm.sha256(canonical({"d": self.dirty, "u": self.untracked, "p": self.unpushed}).encode())

    def as_json(self) -> JsonObj:
        return {"dirty": self.dirty[:LIST_CAP], "untracked": self.untracked[:LIST_CAP],
                "unpushed": self.unpushed[:LIST_CAP],
                "counts": {"dirty": len(self.dirty), "untracked": len(self.untracked),
                           "unpushed": len(self.unpushed)},
                "digest": self.digest()}

    def counts(self) -> str:
        return f"{len(self.dirty)} / {len(self.untracked)} / {len(self.unpushed)}"

    def lines(self, cap: int = 20) -> list[str]:
        out: list[str] = []
        for what, items in (("uncommitted", self.dirty), ("untracked", self.untracked),
                            ("unpushed", self.unpushed)):
            out += [f"  {what}: {x}" for x in items[:cap]]
            if len(items) > cap:
                out.append(f"  {what}: ... {len(items) - cap} more")
        return out


def inventory(p: Path) -> Inventory:
    if not p.is_dir():
        return Inventory()
    dirty = gm.changed_paths(p, untracked=False)
    r = gm.git(p, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if r.returncode != 0:
        raise gm.SetupError(f"git status failed in {p}: {gm.tail(r.stderr)}")
    untracked = [e[3:] for e in r.stdout.split("\0") if e.startswith("?? ")]
    log = gm.git(p, "log", "--format=%h %s", "HEAD", "--not", "--remotes")
    unpushed = [ln for ln in log.stdout.splitlines() if ln] if log.returncode == 0 else []
    return Inventory(sorted(dirty), sorted(untracked), unpushed)


# ----------------------------------------------------------------------------------------------- bytes

@dataclass
class Usage:
    total: int = 0              # disk bytes of every inode under the tree, each once
    exclusive: int = 0          # the part every hard link of which lies inside the tree
    shared: dict[tuple[int, int], tuple[int, int, int]] = field(
        default_factory=dict[tuple[int, int], tuple[int, int, int]])   # (dev, ino) -> (nlink, bytes, links here)


def usage(root: Path, keep_shared: bool = False) -> Usage:
    """Walk `root` without following symbolic links or crossing file systems."""
    u = Usage()
    try:
        top = root.lstat()
    except OSError:
        return u
    if not stat.S_ISDIR(top.st_mode):
        return u
    u.total = u.exclusive = top.st_blocks * 512
    seen: dict[tuple[int, int], list[int]] = {}
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                b = st.st_blocks * 512
                if stat.S_ISDIR(st.st_mode):
                    if st.st_dev == top.st_dev:
                        stack.append(e.path)
                        u.total += b
                        u.exclusive += b
                    continue
                if st.st_nlink <= 1:
                    u.total += b
                    u.exclusive += b
                    continue
                k = (st.st_dev, st.st_ino)
                s = seen.get(k)
                if s is None:
                    seen[k] = [st.st_nlink, b, 1]
                    u.total += b
                else:
                    s[2] += 1
    for nlink, b, here in seen.values():
        if here >= nlink:
            u.exclusive += b
    if keep_shared:
        u.shared = {k: (v[0], v[1], v[2]) for k, v in seen.items()}
    return u


# ------------------------------------------------------------------------------------------ load-bearing

_ref_cache: dict[str, list[tuple[str, Path]]] = {}     # the globs -> their index, built once per process


def ref_globs() -> list[str]:
    env = os.environ.get("CUSTODES_WT_REF_GLOBS")
    return [g for g in env.split(os.pathsep) if g] if env is not None else list(REF_GLOBS_DEFAULT)


def reference_index() -> list[tuple[str, Path]]:
    """(file, absolute path it names) for every path named in an interpreter's .pth, .egg-link or editable
    direct_url.json file outside the repository: a venv importing code from a worktree depends on that worktree."""
    globs = ref_globs()
    ck = os.pathsep.join(globs)
    if ck not in _ref_cache:
        out: list[tuple[str, Path]] = []
        for g in globs:
            for f in sorted(glob.glob(os.path.expanduser(g))):
                try:
                    text = Path(f).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                out += [(f, Path(m.group(1))) for m in ABS_PATH_RE.finditer(text)]
        _ref_cache[ck] = out
    return _ref_cache[ck]


def external_refs(wt_path: Path | str) -> list[str]:
    root = Path(key(wt_path))
    hits: list[str] = []
    for f, p in reference_index():
        try:
            q = Path(os.path.normpath(p))
        except ValueError:
            continue
        if q == root or root in q.parents:
            hits.append(f"{f} -> {q}")
    return hits


def load_bearing(path: str, rec: Mapping[str, object] | None) -> list[str]:
    """Why a worktree must not be retired or reclaimed: paths outside the repository pointing into it, and a
    load_bearing reason recorded in the registry. Empty: nothing known depends on it."""
    out = [f"referenced by {h}" for h in external_refs(path)]
    lb = rec.get("load_bearing") if rec else None
    if isinstance(lb, str) and lb:
        out.append(f"registry: load-bearing infrastructure ({lb})")
    return out


def refuse_if_load_bearing(path: str, rec: Mapping[str, object] | None, what: str) -> None:
    why = load_bearing(path, rec)
    if why:
        raise Refused(f"{what} refused: {path} is load-bearing: " + "; ".join(why)
                      + " (move the dependency off this worktree first)")


# ------------------------------------------------------------------------------------------------ facts

@dataclass
class Facts:
    wt: gm.Worktree
    rec: JsonObj | None = None
    inv: Inventory = field(default_factory=Inventory)
    pr: gm.PR | None = None
    pushed: bool = False             # the branch exists on the remote and has nothing beyond it
    last: _dt.datetime | None = None  # newest of HEAD's commit time and HEAD's latest reflog entry
    use: Usage | None = None
    error: str = ""
    lb: list[str] = field(default_factory=list[str])   # why it is load-bearing (empty: nothing known)

    @property
    def path(self) -> str:
        return key(self.wt.path)


def last_activity(p: Path) -> _dt.datetime | None:
    ts: list[float] = []
    r = gm.git(p, "log", "-1", "--format=%ct", "HEAD")
    if r.returncode == 0 and r.stdout.strip().isdigit():
        ts.append(float(r.stdout.strip()))
    # HEAD's reflog (checkout, commit, reset, rebase), not the index: git status rewrites the index, so a read-only
    # survey would make every worktree look active
    r = gm.git(p, "log", "-g", "-1", "--date=unix", "--format=%gd", "HEAD")
    m = re.search(r"@\{(\d+)\}", r.stdout) if r.returncode == 0 else None
    if m:
        ts.append(float(m.group(1)))
    return _dt.datetime.fromtimestamp(max(ts), _dt.timezone.utc) if ts else None


def gather(wt: gm.Worktree, lines: Sequence[Mapping[str, object]], prs: gm.PRIndex, remote: str) -> Facts:
    f = Facts(wt)
    f.rec = latest(lines, f.path)
    f.lb = load_bearing(f.path, f.rec)
    if wt.missing or wt.bare:
        return f
    try:
        f.inv = inventory(wt.path)
        br = wt.branch
        if br:
            f.pr = prs.best(br) if prs.available else None
            rref = f"refs/remotes/{remote}/{br}"
            f.pushed = gm.ref_exists(wt.path, rref) and gm.count(wt.path, f"{rref}..refs/heads/{br}") == 0
        f.last = last_activity(wt.path)
    except gm.SetupError as e:
        f.error = str(e)
    return f


def find_worktree(top: Path, path: str) -> gm.Worktree | None:
    for w in gm.worktrees(top):
        if key(w.path) == path:
            return w
    return None


def pr_number(pr: gm.PR | None, given: int | None) -> int | None:
    return given if given is not None else (pr.number if pr else None)


# ------------------------------------------------------------------------------------------- provision

def diskguard(need_gb: int, target: Path) -> tuple[int, str]:
    script = os.environ.get("CUSTODES_DISKGUARD", DISKGUARD_DEFAULT)
    if script != "builtin" and Path(script).is_file():
        r = gm.run(["bash", script, str(need_gb)], Path.cwd(), timeout=120)
        return r.returncode, (r.stdout + r.stderr).strip()
    anc = target
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    free = shutil.disk_usage(anc).free
    want = (need_gb + BUILTIN_RESERVE_GB) * GB
    if free < want:
        return 3, f"HOLD: {anc} has {free // GB} GB free, needs {need_gb} + {BUILTIN_RESERVE_GB} reserve GB (built-in)"
    return 0, f"ok: {anc} {free // GB} GB free (built-in check)"


def link_lean(src_top: Path, dst_top: Path) -> str:
    src, dst = src_top / LEAN_REL, dst_top / LEAN_REL
    pk = src / "packages"
    if not (pk.exists() or pk.is_symlink()):
        return f"no {LEAN_REL}/packages in {src_top}; nothing linked (lake fetches on first build)"
    dst.mkdir(parents=True, exist_ok=True)
    if pk.is_symlink():
        target = Path(os.readlink(pk))
        target = target if target.is_absolute() else (pk.parent / target).resolve()
        os.symlink(target, dst / "packages")
        note = f"Lean packages: shared folder {target} (symbolic link, as in {src_top})"
    else:
        r = gm.run(["cp", "-al", str(pk), str(dst / "packages")], dst_top, timeout=1800)
        if r.returncode != 0:
            raise Refused(f"cp -al of {pk} failed: {gm.tail(r.stderr)}; the worktree exists without packages")
        note = f"Lean packages hard-linked from {pk}"
    for name in ("build", "config"):
        if (src / name).exists():
            r = gm.run(["cp", "-a", str(src / name), str(dst / name)], dst_top, timeout=1800)
            if r.returncode != 0:
                raise Refused(f"cp -a of {src / name} failed: {gm.tail(r.stderr)}")
            note += f"; {name} copied"
    return note


def cmd_provision(top: Path, reg: Path, a: argparse.Namespace) -> int:
    path = key(cast("str", a.path))
    branch, task = cast("str", a.branch), cast("str", a.task)
    if Path(path).exists():
        raise Refused(f"{path} already exists")
    check_transition(load_checked(reg), path, "provisioned")
    need = cast("int", a.need_gb)
    rc, out = diskguard(need, Path(path))
    print(out)
    if rc != 0:
        gm.record_incident(f"worktree provision of {path} ({branch}) held by diskguard: {gm.tail(out, 2)}",
                           "provision refused; nothing created", path, category="E-RES")
        raise Refused(f"diskguard holds (exit {rc}); nothing created")
    if gm.ref_exists(top, f"refs/heads/{branch}"):
        r = gm.git(top, "worktree", "add", path, branch)
    else:
        r = gm.git(top, "worktree", "add", "-b", branch, path, cast("str", a.from_ref))
    if r.returncode != 0:
        raise Refused(f"git worktree add failed: {gm.tail(r.stderr)}")
    note = "Lean build not linked (--no-lean)"
    if not a.no_lean:
        src = Path(cast("str", a.packages_from)).resolve() if a.packages_from else gm.worktrees(top)[0].path
        note = link_lean(src, Path(path))
    u = usage(Path(path))
    line = append(reg, "provisioned", {
        "path": path, "branch": branch, "head": gm.git_out(Path(path), "rev-parse", "HEAD"),
        "owner": cast("str", a.owner), "task": task, "pr": cast("int | None", a.pr), "bytes": u.total,
        "bytes_exclusive": u.exclusive, "reason": f"provisioned from {a.from_ref}; {note}; diskguard: {out}"})
    print(f"worktree_life: provisioned {path} [{branch}] task {task}; {note}; "
          f"{gb(u.total)} GB ({gb(u.exclusive)} GB exclusive) at {mst(parse_utc(line['time']))}")
    return 0


# ------------------------------------------------------------------------------- activate and complete

def _registered_fields(cur: Mapping[str, object] | None, wt: gm.Worktree, **over: object) -> JsonObj:
    out: JsonObj = {k: cur.get(k) for k in ("owner", "task", "pr", "load_bearing")} if cur else {}
    out.update({k: v for k, v in over.items() if v is not None})
    out.update({"path": key(wt.path), "branch": wt.branch, "head": wt.head})
    return out


def need_worktree(top: Path, path: str) -> gm.Worktree:
    wt = find_worktree(top, path)
    if wt is None:
        raise Refused(f"{path} is not a worktree of {top}")
    return wt


def cmd_activate(top: Path, reg: Path, a: argparse.Namespace) -> int:
    path = key(cast("str", a.path))
    wt = need_worktree(top, path)
    if wt.missing:
        raise Refused(f"{path}: directory missing")
    cur = check_transition(load_checked(reg), path, "active")
    fields = _registered_fields(cur, wt, owner=a.owner, task=a.task, pr=a.pr)
    if not fields.get("owner"):
        fields["owner"] = default_owner()
    lb = cast("str | None", a.load_bearing)
    if lb is not None:
        fields["load_bearing"] = None if lb.strip().lower() in ("", "none") else lb.strip()
    fields["reason"] = cast("str | None", a.reason) or (f"load-bearing infrastructure: {lb}" if lb else "assigned")
    append(reg, "active", fields)
    print(f"worktree_life: {path} active (owner {fields.get('owner')}, task {fields.get('task')})")
    return 0


def cmd_complete(top: Path, reg: Path, a: argparse.Namespace) -> int:
    path = key(cast("str", a.path))
    wt = need_worktree(top, path)
    if wt.missing or not wt.branch:
        raise Refused(f"{path}: complete needs an existing worktree on a branch")
    cur = check_transition(load_checked(reg), path, "completed")
    greg = gm.registry_for(top, None)
    dirty = gm.changed_paths(wt.path, untracked=False)
    rref = f"refs/remotes/{greg.remote}/{wt.branch}"
    blocks: list[str] = []
    if dirty:
        blocks.append(f"{len(dirty)} uncommitted change(s) to tracked files: {', '.join(dirty[:5])}")
    if not gm.ref_exists(wt.path, rref):
        blocks.append(f"branch {wt.branch} not on {greg.remote} (git push -u {greg.remote} {wt.branch})")
    else:
        n = gm.count(wt.path, f"{rref}..refs/heads/{wt.branch}")
        if n:
            blocks.append(f"{n} commit(s) not pushed to {greg.remote}/{wt.branch}")
    if blocks:
        raise Refused("complete refused: " + "; ".join(blocks))
    prs = gm.pr_index(top)
    fields = _registered_fields(cur, wt, pr=pr_number(prs.best(wt.branch) if prs.available else None, a.pr))
    fields["reason"] = cast("str | None", a.reason) or "committed and pushed"
    append(reg, "completed", fields)
    print(f"worktree_life: {path} completed (PR {fields.get('pr') or 'none'})")
    return 0


# ------------------------------------------------------------------------------------------------ retire

def cmd_retire(top: Path, reg: Path, a: argparse.Namespace) -> int:
    path = key(cast("str", a.path))
    wt = need_worktree(top, path)
    cur = check_transition(load_checked(reg), path, "retired")
    refuse_if_load_bearing(path, cur, "retire")
    abandon = cast("str | None", a.abandon)
    if abandon is not None and not abandon.strip():
        raise Refused("--abandon needs a reason")
    prs = gm.pr_index(top)
    pr = prs.best(wt.branch) if wt.branch and prs.available else None
    if abandon is None:
        if not prs.available:
            raise Refused(f"cannot read PR state ({prs.warning}); retire needs a merged PR or --abandon REASON")
        if pr is None or pr.state != "MERGED":
            raise Refused(f"PR {'#' + str(pr.number) + ' ' + pr.state if pr else 'none'} for "
                          f"{wt.branch or 'detached HEAD'}: retire needs a merged PR or --abandon REASON")
        why = f"PR #{pr.number} merged"
    else:
        why = f"abandoned: {abandon.strip()}"
    inv = inventory(wt.path)
    if not inv.empty():
        print(f"worktree_life: inventory of {path} (uncommitted / untracked / unpushed: {inv.counts()}):")
        print("\n".join(inv.lines()))
        if not a.accept_loss:
            raise Refused("retire refused: the work above would be lost at reclaim; commit and push it, or rerun "
                          "with --accept-loss to record this inventory as accepted")
    u = usage(wt.path)
    fields = _registered_fields(cur, wt, pr=pr.number if pr else None)
    fields.update({"reason": why + (" (directory missing: git metadata only)" if wt.missing else ""),
                   "inventory": inv.as_json(), "accept_loss": bool(a.accept_loss and not inv.empty()),
                   "bytes": u.total, "bytes_exclusive": u.exclusive})
    line = append(reg, "retired", fields)
    print(f"worktree_life: {path} retired ({why}); {gb(u.exclusive)} GB would be recovered")
    print(f"worktree_life: owner authorization token for reclaim: {token_of(line)} "
          f"(reclaim {path} --authorize OWNER:{token_of(line)})")
    return 0


# ----------------------------------------------------------------------------------------------- reclaim

def cmd_reclaim(top: Path, reg: Path, a: argparse.Namespace) -> int:
    path = key(cast("str", a.path))
    lines = load_checked(reg)
    cur = latest(lines, path)
    dry = bool(a.dry_run)
    if state_of(cur) != "retired" or cur is None:
        raise Refused(f"{path} is {state_of(cur) or 'unregistered'}; reclaim needs a retired record")
    refuse_if_load_bearing(path, cur, "reclaim")
    auth = cast("str | None", a.authorize)
    by, _, tok = (auth or "").partition(":")
    authorized = bool(by.strip()) and tok == token_of(cur)
    if not dry and not authorized:
        raise Refused("reclaim refused: no owner authorization (--authorize OWNER:TOKEN, TOKEN being the first "
                      f"{TOKEN_LEN} hex digits of the retired record's sha256)")
    wt = find_worktree(top, path)
    exists = Path(path).is_dir()
    if exists:
        head = gm.git_out(Path(path), "rev-parse", "HEAD")
        inv = inventory(Path(path))
        rec_inv = cur.get("inventory")
        rec_digest = cast("dict[str, object]", rec_inv).get("digest") if isinstance(rec_inv, dict) else None
        if head != cur.get("head") or inv.digest() != rec_digest:
            raise Refused(f"{path} changed since it was retired (HEAD or inventory); retire it again")
    u = usage(Path(path))
    if dry:
        print(f"worktree_life: dry run: would remove {path} [{cur.get('branch')}] and recover "
              f"{gb(u.exclusive)} GB ({gb(u.total)} GB on disk under it); authorization "
              f"{'given' if authorized else 'still needed: --authorize OWNER:' + token_of(cur)}; nothing changed")
        return 0
    if wt is not None:
        force = ["--force"] if (exists and not inventory(Path(path)).empty()) or not exists else []
        r = gm.git(top, "worktree", "remove", *force, path)
        if r.returncode != 0:
            raise Refused(f"git worktree remove failed: {gm.tail(r.stderr)}")
    if Path(path).exists():
        raise Refused(f"{path} still exists after removal; nothing recorded")
    line = append(reg, "reclaimed", {
        "path": path, "branch": cur.get("branch"), "head": cur.get("head"), "owner": cur.get("owner"),
        "task": cur.get("task"), "pr": cur.get("pr"), "bytes": u.total, "bytes_recovered": u.exclusive,
        "authorization": {"by": by.strip(), "token": tok, "retired_sha256": cur.get("sha256")},
        "reason": f"reclaimed with authorization of {by.strip()}"})
    print(f"worktree_life: {path} reclaimed at {mst(parse_utc(line['time']))}; {gb(u.exclusive)} GB recovered")
    return 0


# ---------------------------------------------------------------------------------------- status, verify

def blockers(f: Facts) -> str:
    st = state_of(f.rec)
    if f.wt.missing:
        return "directory missing: git metadata only (git worktree prune frees nothing)"
    if f.error:
        return f"not analyzed: {f.error}"
    if st == "retired":
        return "reclaim: owner authorization (token " + token_of(f.rec or {}) + ")"
    if st == "reclaimed":
        return "none (reclaimed)"
    out: list[str] = [f"retire and reclaim: load-bearing ({'; '.join(f.lb)})"] if f.lb else []
    if st in (None, "provisioned", "active"):
        if f.inv.dirty:
            out.append(f"complete: {len(f.inv.dirty)} uncommitted")
        if not f.wt.branch:
            out.append("complete: detached HEAD")
        elif not f.pushed:
            out.append("complete: branch not pushed")
    if f.pr is None or f.pr.state != "MERGED":
        out.append("retire: PR " + (f"#{f.pr.number} {f.pr.state}" if f.pr else "none") + " (or --abandon)")
    if not f.inv.empty():
        out.append(f"retire: inventory {f.inv.counts()} (or --accept-loss)")
    return "; ".join(out) or "none"


def all_facts(top: Path, lines: Sequence[Mapping[str, object]], need_prs: bool = True) -> list[Facts]:
    greg = gm.registry_for(top, None)
    prs = gm.pr_index(top) if need_prs else gm.PRIndex(False)
    wts = gm.worktrees(top)

    def one(w: gm.Worktree) -> Facts:
        return gather(w, lines, prs, greg.remote)
    with concurrent.futures.ThreadPoolExecutor(max_workers=gm.MAX_WORKERS) as ex:
        return list(ex.map(one, wts))


def cmd_status(top: Path, reg: Path, a: argparse.Namespace) -> int:
    lines = load_checked(reg)
    facts = all_facts(top, lines)
    if a.sizes:
        def measure(f: Facts) -> Usage:
            return usage(f.wt.path)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for f, u in zip(facts, ex.map(measure, facts)):
                f.use = u
    now = utc_now()
    listed = {f.path for f in facts}
    gone = sorted({str(d.get("path")) for d in lines} - listed)
    rows: list[JsonObj] = []
    for f in facts:
        t = parse_utc(f.rec.get("time")) if f.rec else f.last
        rows.append({"path": f.path, "branch": f.wt.branch or "(detached)", "state": state_of(f.rec) or "unregistered",
                     "age": span((now - t).total_seconds()) if t else "n/a",
                     "bytes": f.use.total if f.use else None, "bytes_exclusive": f.use.exclusive if f.use else None,
                     "pr": f"#{f.pr.number} {f.pr.state}" if f.pr else "none", "blocks": blockers(f)})
    for p in gone:
        rec = latest(lines, p) or {}
        t = parse_utc(rec.get("time"))
        rows.append({"path": p, "branch": rec.get("branch"), "state": state_of(rec), "pr": rec.get("pr"),
                     "age": span((now - t).total_seconds()) if t else "n/a", "bytes": None, "bytes_exclusive": None,
                     "blocks": "not a worktree any more"})
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    for r in rows:
        size = f" {gb(cast('int', r['bytes']))} GB ({gb(cast('int', r['bytes_exclusive']))} excl)" \
            if r["bytes"] is not None else ""
        print(f"{r['state']:<12} {r['path']} [{r['branch']}] age {r['age']} PR {r['pr']}{size}\n"
              f"    next: {r['blocks']}")
    print(f"worktree_life status: {len(rows)} worktree(s), {len(lines)} registry line(s), chain intact")
    return 0


def cmd_verify(reg: Path) -> int:
    lines, probs = read_registry(reg)
    for p in probs:
        print(f"broken: {p}")
    print(f"worktree_life verify: {reg}: {len(lines)} line(s), " + ("chain intact" if not probs else
                                                                 f"{len(probs)} problem(s)"))
    return 1 if probs else 0


# ------------------------------------------------------------------------------------------------ backfill

PROPOSED = ("keep (main checkout)", "load-bearing (keep)", "active", "completed", "retire", "retire with inventory", "owner decision",
            "prunable metadata")


def classify(f: Facts, stale_days: int, now: _dt.datetime) -> tuple[str, str]:
    if f.wt.missing:
        return "prunable metadata", "directory missing; git worktree prune removes the stale entry, 0 bytes"
    if f.wt.is_main:
        return "keep (main checkout)", "the repository's main worktree"
    if f.lb:
        return "load-bearing (keep)", "infrastructure: " + "; ".join(f.lb)
    if f.error:
        return "owner decision", f"not analyzed: {f.error}"
    pr = f.pr
    if pr is not None and pr.state == "MERGED":
        if f.inv.empty():
            return "retire", f"PR #{pr.number} merged; nothing uncommitted, untracked or unpushed"
        return "retire with inventory", f"PR #{pr.number} merged; inventory {f.inv.counts()} needs the owner's review"
    if pr is not None and pr.state == "OPEN":
        if f.inv.dirty or not f.pushed:
            return "active", f"PR #{pr.number} open; uncommitted or unpushed work"
        return "completed", f"PR #{pr.number} open; committed and pushed"
    if pr is not None:
        return "owner decision", f"PR #{pr.number} closed without merge"
    age = (now - f.last).total_seconds() / 86400 if f.last else None
    if age is not None and age < stale_days:
        return "active", f"no PR; last activity {age:.1f} d ago"
    what = "detached HEAD" if not f.wt.branch else "no PR"
    lost = "nothing to lose" if f.inv.empty() else f"inventory {f.inv.counts()}"
    return "owner decision", f"{what}; last activity {'n/a' if age is None else f'{age:.1f} d'} ago; {lost}"


def cmd_backfill(top: Path, reg: Path, a: argparse.Namespace) -> int:
    lines = load_checked(reg)
    now = utc_now()
    facts = all_facts(top, lines)
    stale = cast("int", a.stale_days)
    props = [classify(f, stale, now) for f in facts]
    tiers = (("retire",), ("retire", "retire with inventory"), ("retire", "retire with inventory", "owner decision"))
    single = [0, 0, 0]
    total_unique = 0
    shared: dict[tuple[int, int], list[int]] = {}      # (dev, ino) -> [nlink, bytes, links in tier 0, 1, 2]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(usage, f.wt.path, True): i for i, f in enumerate(facts)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            u = fut.result()
            single_i = u.total - sum(b for _n, b, _h in u.shared.values())
            total_unique += single_i
            for t, names in enumerate(tiers):
                if props[i][0] in names:
                    single[t] += single_i
            for k, (n, b, here) in u.shared.items():
                s = shared.get(k)
                if s is None:
                    s = shared[k] = [n, b, 0, 0, 0]
                    total_unique += b
                for t, names in enumerate(tiers):
                    if props[i][0] in names:
                        s[2 + t] += here
            facts[i].use = Usage(u.total, u.exclusive)
    recl = [single[t] + sum(s[1] for s in shared.values() if s[2 + t] >= s[0]) for t in range(3)]
    counts = {p: sum(1 for x in props if x[0] == p) for p in PROPOSED}
    data: JsonObj = {
        "generated": iso_utc(now), "repo": str(top), "worktrees": len(facts), "counts": counts,
        "bytes_on_disk": total_unique, "reclaimable_retire": recl[0], "reclaimable_with_inventory": recl[1],
        "reclaimable_with_owner_decisions": recl[2], "prunable_metadata": counts["prunable metadata"],
        "rows": [{"path": f.path, "branch": f.wt.branch, "pr": f"#{f.pr.number} {f.pr.state}" if f.pr else None,
                  "proposed": p, "why": w, "last": iso_utc(f.last) if f.last else None,
                  "bytes": f.use.total if f.use else 0, "bytes_exclusive": f.use.exclusive if f.use else 0,
                  "inventory": f.inv.as_json(), "registry_state": state_of(f.rec)}
                 for f, (p, w) in zip(facts, props)]}
    if a.json:
        Path(cast("str", a.json)).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    md = proposal_markdown(facts, props, data, stale, now)
    if a.markdown:
        Path(cast("str", a.markdown)).write_text(md, encoding="utf-8")
    else:
        print(md)
    print(f"worktree_life backfill: {len(facts)} worktrees; " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f"; reclaimable {gb(recl[0])} GB (retire), {gb(recl[1])} GB (with inventory), "
            f"{gb(recl[2])} GB (with owner decisions); prunable metadata {counts['prunable metadata']}; "
            "report only, nothing changed", file=sys.stderr)
    return 0


def proposal_markdown(facts: Sequence[Facts], props: Sequence[tuple[str, str]], data: Mapping[str, object],
                      stale: int, now: _dt.datetime) -> str:
    counts = cast("dict[str, int]", data["counts"])
    out = ["# Worktree reclaim proposal", "",
           f"Generated {mst(now)} by `tools/worktree_life.py backfill` (report mode). Nothing was removed, pruned "
           "or retired. Every proposed state below is a proposal for the owner; no transition is recorded until "
           "the owner approves it and the lifecycle command runs.", "",
           "## Method", "",
           "- Worktrees: `git worktree list --porcelain` of the repository.",
           "- PR state from `gh pr list --state all` (the PR of each branch: open, else latest merged, else latest "
           "closed). Merged is read from the PR, never from git ancestry, because squash merges leave the branch's "
           "commits off main.",
           "- Inventory per worktree: uncommitted changes to tracked files, untracked files that are not ignored, "
           "and commits on no remote (`git log HEAD --not --remotes`).",
           f"- Stale: no PR and no activity (newest of HEAD's commit time and its latest reflog entry) for {stale} "
           "days. The index's mtime is not used: git status rewrites it, so any survey would refresh it.",
           "- Bytes are disk blocks, each inode counted once. Reclaimable bytes count an inode only when every one "
           "of its hard links lies inside the set of worktrees proposed for removal, so Lean packages hard-linked "
           "from a kept checkout count as zero.",
           "- Prunable metadata is git's sense of prunable: the directory is already gone and only the "
           "administrative entry remains. Pruning it recovers no disk space, so it is counted apart from "
           "reclaimable bytes.", "",
           "## Counts by proposed state", "", "| proposed state | worktrees |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in counts.items()]
    out += [f"| total | {len(facts)} |", "",
            "## Bytes", "", "| measure | GB |", "|---|---|",
            f"| on disk under all worktrees (each inode once) | {gb(cast('int', data['bytes_on_disk']))} |",
            f"| reclaimable: retire (clean, PR merged) | {gb(cast('int', data['reclaimable_retire']))} |",
            f"| reclaimable: retire plus retire with inventory | "
            f"{gb(cast('int', data['reclaimable_with_inventory']))} |",
            f"| reclaimable: all of the above plus every owner decision | "
            f"{gb(cast('int', data['reclaimable_with_owner_decisions']))} |",
            f"| prunable metadata entries (0 bytes each) | {counts['prunable metadata']} |", "",
            "## Worktrees", "",
            "| worktree | branch | PR | proposed | why | last activity | GB | GB exclusive | "
            "uncommitted / untracked / unpushed |", "|---|---|---|---|---|---|---|---|---|"]
    order = {p: i for i, p in enumerate(PROPOSED)}
    pairs = sorted(zip(facts, props), key=lambda x: (order[x[1][0]], x[0].path))
    for f, (p, w) in pairs:
        out.append(f"| `{f.path}` | {f.wt.branch or '(detached)'} | "
                   f"{'#' + str(f.pr.number) + ' ' + f.pr.state if f.pr else 'none'} | {p} | {w} | {mst(f.last)} | "
                   f"{gb(f.use.total) if f.use else '0.00'} | {gb(f.use.exclusive) if f.use else '0.00'} | "
                   f"{f.inv.counts()} |")
    inv_rows = [(f, p) for f, (p, _w) in pairs if not f.inv.empty()]
    if inv_rows:
        out += ["", "## Inventories that block a clean retirement", "",
                "Each item would be lost at reclaim. The owner decides per worktree: commit and push it, or accept "
                "the loss (`retire --accept-loss` records this inventory in the registry).", ""]
        for f, p in inv_rows:
            out += [f"### `{f.path}` ({p})", "", "```"] + [ln.strip() for ln in f.inv.lines(10)] + ["```", ""]
    out += ["", "## How each proposal would be acted on (after owner approval only)", "",
            "- retire: `worktree_life.py retire PATH` (refuses unless the PR is merged and the inventory is empty).",
            "- retire with inventory: `worktree_life.py retire PATH --accept-loss` once the owner accepts the listed "
            "inventory.",
            "- owner decision: `worktree_life.py retire PATH --abandon REASON` or `activate PATH --task T`.",
            "- reclaim: `worktree_life.py reclaim PATH --authorize OWNER:TOKEN`, TOKEN from the retired record; "
            "`--dry-run` first.",
            "- load-bearing (keep): nothing; retire and reclaim refuse it while a path outside the repository "
            "points into it or its record carries a load_bearing reason.",
            "- prunable metadata: `git worktree prune` removes the stale entries; it recovers no disk space."]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------------- main

def default_owner() -> str:
    return os.environ.get("CUSTODES_WT_OWNER") or getpass.getuser()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=".", help="a path inside the checkout (default: the current directory)")
    common.add_argument("--registry", help="the lifecycle registry (default: $CUSTODES_WORKTREE_REGISTRY or "
                                           "~/.cache/custodes/worktrees/registry.jsonl)")
    owner = default_owner()
    p = sub.add_parser("provision", parents=[common])
    p.add_argument("path")
    p.add_argument("branch")
    p.add_argument("--task", required=True)
    p.add_argument("--owner", default=owner)
    p.add_argument("--pr", type=int)
    p.add_argument("--from", dest="from_ref", default="origin/main")
    p.add_argument("--need-gb", type=int, default=DEFAULT_NEED_GB)
    p.add_argument("--packages-from", help="the checkout whose Lean packages are linked (default: the main worktree)")
    p.add_argument("--no-lean", action="store_true")
    p = sub.add_parser("activate", parents=[common])
    p.add_argument("path")
    p.add_argument("--owner")
    p.add_argument("--task")
    p.add_argument("--pr", type=int)
    p.add_argument("--reason")
    p.add_argument("--load-bearing", help="record the worktree as load-bearing infrastructure for this reason "
                                          "(retire and reclaim then refuse it); 'none' clears it")
    p = sub.add_parser("complete", parents=[common])
    p.add_argument("path")
    p.add_argument("--pr", type=int)
    p.add_argument("--reason")
    p = sub.add_parser("retire", parents=[common])
    p.add_argument("path")
    p.add_argument("--abandon", help="retire without a merged PR, for this reason")
    p.add_argument("--accept-loss", action="store_true", help="record the listed inventory as accepted")
    p = sub.add_parser("reclaim", parents=[common])
    p.add_argument("path")
    p.add_argument("--authorize", help="OWNER:TOKEN, TOKEN from the retired record")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("status", parents=[common])
    p.add_argument("--sizes", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("backfill", parents=[common])
    p.add_argument("--markdown")
    p.add_argument("--json")
    p.add_argument("--stale-days", type=int, default=DEFAULT_STALE_DAYS)
    sub.add_parser("verify", parents=[common])
    a = ap.parse_args(argv)
    reg = registry_path(cast("str | None", a.registry))
    cmd = cast("str", a.cmd)
    try:
        if cmd == "verify":
            return cmd_verify(reg)
        top = gm.toplevel(Path(cast("str", a.repo)).resolve())
        if cmd == "provision" and a.owner is None:
            a.owner = owner
        handlers = {"provision": cmd_provision, "activate": cmd_activate, "complete": cmd_complete,
                    "retire": cmd_retire, "reclaim": cmd_reclaim, "status": cmd_status, "backfill": cmd_backfill}
        return handlers[cmd](top, reg, a)
    except Refused as e:
        print(f"worktree_life: refused: {e}", file=sys.stderr)
        return 1
    except gm.SetupError as e:
        print(f"worktree_life: setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
