#!/usr/bin/env python3
"""Basic git maintenance for this repository and its worktrees: find, and where safe fix, stale generated files,
stranded branches and drifted copies (standard library only).

    git_maint.py check [--repo P] [--all-worktrees] [--kinds K,K] [--behind N] [--registry F] [--json]
                       [--markdown FILE]
    git_maint.py check --preflight [--repo P]      (warnings for the runner's preflight; always exit 0)
    git_maint.py fix [--repo P] [--only generated-stale] [--hook NAME] [--registry F]
    git_maint.py rebase-main [--repo P] [--no-fetch] [--registry F]
    git_maint.py publish --title T --body FILE [--repo P] [--registry F]
    git_maint.py prune [--repo P] [--yes]

check is read-only: exit 0 clean, 1 findings, 2 setup error. Every finding is printed with its kind and the
exact command that resolves it. The kinds:

  generated-stale       a registered generated file differs from a fresh generation (the generator's own check)
  unpushed              a local branch with commits not on its remote branch, or commits on no remote at all
  no-pr                 a pushed branch with commits not on origin/main and no open or merged PR (gh; skipped
                        with a warning when gh is unavailable)
  behind-main           the merge base with origin/main is more than N commits behind it (registry, default 20)
  dirty-generated-only  every uncommitted change of the worktree is a registered generated file
  dirty                 other uncommitted changes (reported, never touched)
  prunable              a clean worktree whose branch's PR is MERGED, with no commit after the PR's head
  copy-drift            an external copy differs from its repository file (~/.config/custodes/copies.toml)

Generated files are declared in custodes/tools/generated.toml (paths, generator command, check command). An entry
with tracked = false (R039: the feature audit and both repository maps) is gitignored build output published by CI:
its check is that the generator runs, exits 0 and is deterministic, and fix, rebase-main and the hooks never commit
its paths (rebase-main only resolves a leftover conflict on them by taking main's side, which deleted them). "Merged"
is read from the PR state through gh, never from git ancestry: squash merges leave the branch's commits off main.

fix applies only safe, local, reversible actions and prints each: it regenerates every stale (or uncommitted)
generated file and commits exactly those paths on the current branch, and syncs a drifted copy from its source
only when the target is unchanged since the last recorded sync (otherwise it reports copy-conflict and touches
nothing). It never pushes, never opens or merges a PR, never deletes a branch or worktree, never discards
uncommitted work, and never stages a file outside the registry and the copies config. rebase-main rebases onto
origin/main and finishes the rebase itself only when every conflicted path is a registered generated file
(main's side is taken, then everything is regenerated and committed); any other conflict aborts the rebase.
publish (push and open a PR) and prune (remove prunable worktrees, --yes) are explicit only, never run by a hook.
Every applied fix, rebase resolution and copy sync appends one draft incident (custodes_cert.incidents).

The kind "prunable" here means a merged, clean worktree; git's own "prunable" (git worktree list) means a stale
administrative entry whose directory is already gone. Worktree lifecycle (provision, retire with an inventory, reclaim
only with the owner's recorded authorization, refusal of load-bearing worktrees) is tools/worktree_life.py; prune is
outside that registry, so worktree_life.py reclaim is the governed path for removing a worktree.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent                  # custodes/tools
REGISTRY_REL = "custodes/tools/generated.toml"          # relative to the repository top
REGISTRY_SCHEMA = "custodes.generated/1"
COPIES_SCHEMA = "custodes.copies/1"
DEFAULT_BEHIND = 20
KINDS = ("generated-stale", "unpushed", "no-pr", "behind-main", "dirty-generated-only", "dirty", "prunable",
         "copy-drift")
FIX_MESSAGE = "Generated files regenerated (git_maint fix)"
SYNC_MESSAGE = "Copy synced (git_maint fix)"
CO_AUTHOR = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
HOOK_OFF = "CUSTODES_GIT_MAINT_HOOK"                   # =off: the hooks and fix --hook do nothing
GIT_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR")
MAX_WORKERS = 8

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, Any]:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
else:  # pyproject's floor is 3.10, where tomllib does not exist
    def load_toml(path: Path) -> dict[str, Any]:
        raise SetupError(f"git_maint needs Python 3.11+ (tomllib) to read {path}")


class SetupError(Exception):
    """Not a repository, a malformed registry or config, a git command that failed: exit 2."""


# ------------------------------------------------------------------------------------------- processes

def clean_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment without the variables a git hook sets (GIT_DIR and friends would pin every git call to the
    hook's repository and work tree), with bytecode writing off."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_ENV_DROP}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def run(argv: Sequence[str], cwd: Path, extra: Mapping[str, str] | None = None,
        timeout: int = 900) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(list(argv), cwd=cwd, env=clean_env(extra), capture_output=True, text=True,
                              check=False, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError as e:
        return subprocess.CompletedProcess(list(argv), 127, "", str(e))
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(argv), 124, "", f"timed out after {timeout} s")


def git(repo: Path, *args: str, extra: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return run(["git", "-C", str(repo), *args], repo, extra)


def git_out(repo: Path, *args: str) -> str:
    r = git(repo, *args)
    if r.returncode != 0:
        raise SetupError(f"git {' '.join(args)} failed in {repo}: {tail(r.stderr)}")
    return r.stdout.strip()


def tail(text: str, n: int = 3) -> str:
    return " | ".join(text.strip().splitlines()[-n:])


def count(repo: Path, *revs: str) -> int:
    return int(git_out(repo, "rev-list", "--count", *revs) or "0")


def ref_exists(repo: Path, ref: str) -> bool:
    return git(repo, "rev-parse", "--verify", "-q", ref + "^{commit}").returncode == 0


def toplevel(repo: Path) -> Path:
    return Path(git_out(repo, "rev-parse", "--show-toplevel"))


def current_branch(repo: Path) -> str:
    r = git(repo, "symbolic-ref", "-q", "--short", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else ""


def in_progress(repo: Path) -> str:
    """The git operation in progress in this worktree (rebase, merge, cherry-pick, revert), or ''."""
    for name, what in (("rebase-merge", "rebase"), ("rebase-apply", "rebase"), ("MERGE_HEAD", "merge"),
                       ("CHERRY_PICK_HEAD", "cherry-pick"), ("REVERT_HEAD", "revert")):
        p = git_out(repo, "rev-parse", "--path-format=absolute", "--git-path", name)
        if Path(p).exists():
            return what
    return ""


def changed_paths(repo: Path, untracked: bool = True) -> list[str]:
    """Every path with uncommitted changes (staged, unstaged, untracked unless untracked=False)."""
    r = git(repo, "status", "--porcelain=v1", "-z", f"--untracked-files={'normal' if untracked else 'no'}")
    if r.returncode != 0:
        raise SetupError(f"git status failed in {repo}: {tail(r.stderr)}")
    parts = r.stdout.split("\0")
    out: list[str] = []
    i = 0
    while i < len(parts):
        ent = parts[i]
        i += 1
        if not ent:
            continue
        out.append(ent[3:])
        if ent[0] in "RC":     # a rename or copy carries its original path as the next field
            i += 1
    return out


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def me() -> str:
    """The command line that runs this script, for the printed resolutions."""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"


# --------------------------------------------------------------------------------------------- registry

@dataclass(frozen=True)
class Generated:
    """One generated artifact: the files it writes, the command that writes them, the command that checks them."""
    name: str
    paths: tuple[str, ...]
    generate: tuple[str, ...]
    check: tuple[str, ...]
    requires: str
    pdf_flag: str = ""
    tracked: bool = True      # False (R039): the files are gitignored build output; git_maint never commits them


@dataclass(frozen=True)
class Registry:
    entries: tuple[Generated, ...] = ()
    behind_main: int = DEFAULT_BEHIND
    remote: str = "origin"
    main: str = "main"
    source: str = ""

    @property
    def main_ref(self) -> str:
        return f"{self.remote}/{self.main}"

    def paths(self) -> set[str]:
        """The tracked generated paths: the only ones git_maint regenerates and commits."""
        return {p for g in self.entries if g.tracked for p in g.paths}

    def untracked_paths(self) -> set[str]:
        """The paths of entries with tracked = false: never committed, never tracked (tests/test_untracked_generated.py)."""
        return {p for g in self.entries if not g.tracked for p in g.paths}


def _str_list(v: object, what: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in cast("list[object]", v)):
        raise SetupError(f"{what} must be a non-empty list of strings")
    return tuple(cast("list[str]", v))


def load_registry(path: Path) -> Registry:
    """The registry at `path`; an empty one (nothing registered) when the file does not exist."""
    if not path.is_file():
        return Registry(source=f"{path} (absent)")
    try:
        data = load_toml(path)
    except SetupError:
        raise
    except Exception as e:  # noqa: BLE001  (a TOML syntax error is a setup error of the registry)
        raise SetupError(f"{path}: {e}") from e
    if data.get("schema") != REGISTRY_SCHEMA:
        raise SetupError(f"{path}: schema is {data.get('schema')!r}, expected {REGISTRY_SCHEMA!r}")
    behind, remote, main = data.get("behind_main", DEFAULT_BEHIND), data.get("remote", "origin"), data.get("main", "main")
    if isinstance(behind, bool) or not isinstance(behind, int) or behind < 0:
        raise SetupError(f"{path}: behind_main must be a non-negative integer")
    if not isinstance(remote, str) or not isinstance(main, str) or not remote or not main:
        raise SetupError(f"{path}: remote and main must be non-empty strings")
    raw = data.get("generated", [])
    if not isinstance(raw, list):
        raise SetupError(f"{path}: [[generated]] must be an array of tables")
    entries: list[Generated] = []
    for n, item in enumerate(cast("list[object]", raw)):
        if not isinstance(item, dict):
            raise SetupError(f"{path}: generated entry {n} is not a table")
        ent = cast("dict[str, object]", item)
        name, requires, pdf = ent.get("name"), ent.get("requires"), ent.get("pdf_flag", "")
        if not isinstance(name, str) or not name or not isinstance(requires, str) or not requires \
                or not isinstance(pdf, str):
            raise SetupError(f"{path}: generated entry {n} needs a name and a requires path (strings)")
        trk = ent.get("tracked", True)
        if not isinstance(trk, bool):
            raise SetupError(f"{path}: {name}.tracked must be true or false")
        entries.append(Generated(name, _str_list(ent.get("paths"), f"{path}: {name}.paths"),
                                 _str_list(ent.get("generate"), f"{path}: {name}.generate"),
                                 _str_list(ent.get("check"), f"{path}: {name}.check"), requires, pdf, trk))
    return Registry(tuple(entries), behind, remote, main, str(path))


def expand(argv: Sequence[str]) -> list[str]:
    return [sys.executable if a == "{python}" else a for a in argv]


def untracked_problem(top: Path, g: Generated) -> str | None:
    """An entry with tracked = false is sound when its generator runs, exits 0 and is deterministic: the generator's
    own check right after a generation passes, i.e. a second generation equals the first (PDFs are not generated here:
    pdflatex output is not compared). There is no committed copy to compare with."""
    argv = expand(g.generate) + ([g.pdf_flag] if g.pdf_flag else [])
    r = run(argv, top)
    if r.returncode != 0:
        return f"{g.name}: generator exited {r.returncode}: {tail(r.stderr or r.stdout, 1)}"
    r = run(expand(g.check), top)
    if r.returncode != 0:
        return (f"{g.name}: not deterministic, a second generation differs (exit {r.returncode}): "
                f"{tail(r.stderr or r.stdout, 1)}")
    return None


def stale_entries(top: Path, reg: Registry, tracked_only: bool = False) -> tuple[list[tuple[Generated, str]], list[str]]:
    """The registered entries whose own check fails here, with its detail, and notes on entries not checked.
    A tracked = false entry is judged by untracked_problem (runs, exits 0, deterministic) unless tracked_only."""
    stale: list[tuple[Generated, str]] = []
    notes: list[str] = []
    for g in reg.entries:
        if not (top / g.requires).is_file():
            notes.append(f"{g.name}: generator {g.requires} absent in this checkout; not checked")
            continue
        if not g.tracked:
            why = None if tracked_only else untracked_problem(top, g)
            if why:
                stale.append((g, why))
            continue
        r = run(expand(g.check), top)
        if r.returncode != 0:
            stale.append((g, f"{g.name}: check exited {r.returncode}: {tail(r.stderr or r.stdout, 1)}"))
    return stale, notes


def tracked(top: Path, path: str) -> bool:
    return bool(git(top, "ls-files", "--", path).stdout.strip())


def tracked_violations(top: Path, reg: Registry) -> list[str]:
    """Paths of tracked = false entries that git tracks anyway (a regenerated file committed back, R039)."""
    return sorted(p for p in reg.untracked_paths() if tracked(top, p))


# ------------------------------------------------------------------------------------------ worktrees

@dataclass
class Worktree:
    path: Path
    head: str = ""
    branch: str = ""           # short name; '' when detached
    bare: bool = False
    missing: bool = False
    is_main: bool = False


def worktrees(repo: Path) -> list[Worktree]:
    out: list[Worktree] = []
    for block in git_out(repo, "worktree", "list", "--porcelain").split("\n\n"):
        wt: Worktree | None = None
        for line in block.splitlines():
            key, _, val = line.partition(" ")
            if key == "worktree":
                wt = Worktree(Path(val), is_main=not out)
            elif wt is None:
                continue
            elif key == "HEAD":
                wt.head = val
            elif key == "branch":
                wt.branch = val.removeprefix("refs/heads/")
            elif key == "bare":
                wt.bare = True
            elif key == "prunable":
                wt.missing = True
        if wt is not None:
            wt.missing = wt.missing or not wt.path.is_dir()
            out.append(wt)
    return out


# ------------------------------------------------------------------------------------------------- PRs

@dataclass(frozen=True)
class PR:
    number: int
    state: str                 # OPEN, MERGED, CLOSED
    head_oid: str


@dataclass
class PRIndex:
    available: bool
    by_branch: dict[str, list[PR]] = field(default_factory=dict[str, list[PR]])
    warning: str = ""

    def best(self, branch: str) -> PR | None:
        """The PR that speaks for a branch: an open one, else the latest merged, else the latest closed."""
        prs = self.by_branch.get(branch, [])
        for state in ("OPEN", "MERGED", "CLOSED"):
            hits = sorted((p for p in prs if p.state == state), key=lambda p: p.number)
            if hits:
                return hits[-1]
        return None


def gh_argv() -> list[str]:
    return shlex.split(os.environ.get("CUSTODES_GH", "gh"))


def pr_index(repo: Path) -> PRIndex:
    r = run([*gh_argv(), "pr", "list", "--state", "all", "--limit", "1000", "--json",
             "number,state,headRefName,headRefOid,isCrossRepository"], repo, timeout=120)
    if r.returncode != 0:
        return PRIndex(False, warning=f"gh unavailable (exit {r.returncode}: {tail(r.stderr, 1)}); "
                                      "no-pr and prunable not checked")
    try:
        items = cast("object", json.loads(r.stdout or "[]"))
    except json.JSONDecodeError as e:
        return PRIndex(False, warning=f"gh printed no JSON ({e}); no-pr and prunable not checked")
    idx = PRIndex(True)
    if not isinstance(items, list):
        return PRIndex(False, warning="gh printed no list; no-pr and prunable not checked")
    for it in cast("list[object]", items):
        if not isinstance(it, dict):
            continue
        d = cast("dict[str, object]", it)
        if d.get("isCrossRepository") is True:      # a fork's branch of the same name is not ours
            continue
        num, state, head, oid = d.get("number"), d.get("state"), d.get("headRefName"), d.get("headRefOid", "")
        if isinstance(num, int) and isinstance(state, str) and isinstance(head, str) and isinstance(oid, str):
            idx.by_branch.setdefault(head, []).append(PR(num, state.upper(), oid))
    return idx


# -------------------------------------------------------------------------------------------- findings

@dataclass(frozen=True)
class Finding:
    kind: str
    path: str
    branch: str
    detail: str
    resolve: str

    def lines(self) -> list[str]:
        return [f"{self.kind}: {self.path} [{self.branch or 'detached'}] {self.detail}",
                f"    resolve: {self.resolve}"]


@dataclass
class Facts:
    wt: Worktree
    ahead: int | None = None
    behind: int | None = None
    changed: list[str] = field(default_factory=list[str])
    pr: PR | None = None
    findings: list[Finding] = field(default_factory=list[Finding])
    notes: list[str] = field(default_factory=list[str])

    def kinds(self) -> list[str]:
        return sorted({f.kind for f in self.findings}, key=KINDS.index)


@dataclass(frozen=True)
class Opts:
    kinds: frozenset[str]
    behind: int
    registry: Path | None      # one registry for every worktree; None: each worktree's own


def registry_for(top: Path, override: Path | None) -> Registry:
    return load_registry(override or top / REGISTRY_REL)


def analyze(wt: Worktree, base: Registry, prs: PRIndex, opts: Opts, current: bool) -> Facts:
    """Every finding of one worktree (copy-drift excepted: that is a property of the checkout run in)."""
    f = Facts(wt)
    p, br, q = wt.path, wt.branch, shlex.quote(str(wt.path))
    if wt.bare or wt.missing:
        f.notes.append("bare repository" if wt.bare else "worktree directory missing (git worktree prune)")
        return f

    def add(kind: str, detail: str, resolve: str) -> None:
        if kind in opts.kinds:
            f.findings.append(Finding(kind, str(p), br, detail, resolve))

    reg = registry_for(p, opts.registry)
    main_ref = base.main_ref
    if ref_exists(p, main_ref):
        f.ahead, f.behind = count(p, f"{main_ref}..HEAD"), count(p, f"HEAD..{main_ref}")
    else:
        f.notes.append(f"{main_ref} not found; ahead, behind and no-pr not measured")
    # generated-stale: each generator's own check decides
    if "generated-stale" in opts.kinds:
        stale, notes = stale_entries(p, reg)
        f.notes += notes
        for g, detail in stale:
            add("generated-stale", detail, f"{me()} fix --repo {q}" if g.tracked
                else f"repair the generator {g.requires} (its output is gitignored; nothing to commit)")
    # dirty-generated-only / dirty
    f.changed = changed_paths(p)
    gen = reg.paths()
    if f.changed:
        others = [c for c in f.changed if c not in gen]
        if others:
            add("dirty", f"{len(f.changed)} uncommitted path(s), e.g. {', '.join(others[:3])}",
                f"git -C {q} status   (commit, stash or discard by hand; never touched by git_maint)")
        else:
            add("dirty-generated-only", f"only generated files uncommitted: {', '.join(f.changed[:4])}",
                f"{me()} fix --repo {q}")
    # unpushed
    remote_ref = f"refs/remotes/{base.remote}/{br}" if br else ""
    pushed = bool(br) and ref_exists(p, remote_ref)
    if pushed:
        unpushed_n, where = count(p, f"{remote_ref}..refs/heads/{br}"), f"not on {base.remote}/{br}"
    elif br:
        unpushed_n, where = count(p, f"refs/heads/{br}", "--not", "--remotes"), "on no remote (no remote branch)"
    else:
        unpushed_n, where = count(p, "HEAD", "--not", "--remotes"), "on no remote (detached HEAD)"
    if unpushed_n:
        add("unpushed", f"{unpushed_n} commit(s) {where}",
            f"git -C {q} push -u {base.remote} {shlex.quote(br)}" if br
            else f"git -C {q} switch -c NAME && git -C {q} push -u {base.remote} NAME")
    # PR state (gh), no-pr, prunable
    f.pr = prs.best(br) if br and prs.available else None
    if pushed and br != base.main and prs.available and ref_exists(p, main_ref) \
            and count(p, f"{main_ref}..{remote_ref}") and (f.pr is None or f.pr.state == "CLOSED"):
        add("no-pr", f"pushed with commits not on {main_ref} and no open or merged PR",
            f"cd {q} && {me()} publish --title TITLE --body BODY_FILE")
    # behind-main
    if f.behind is not None and f.behind > opts.behind:
        add("behind-main", f"merge base {f.behind} commits behind {main_ref} (limit {opts.behind})",
            f"git -C {q} merge --ff-only {main_ref}" if br == base.main else f"{me()} rebase-main --repo {q}")
    # prunable: never the main worktree, never the one run in
    if "prunable" in opts.kinds and br and not wt.is_main and not current and f.pr is not None \
            and f.pr.state == "MERGED":
        if f.changed:
            f.notes.append(f"not prunable: PR {f.pr.number} merged but the worktree has uncommitted changes")
        elif not (f.pr.head_oid and ref_exists(p, f.pr.head_oid)):
            f.notes.append(f"not prunable: PR {f.pr.number} head {f.pr.head_oid[:12]} not in this repository")
        elif count(p, f"{f.pr.head_oid}..refs/heads/{br}"):
            f.notes.append(f"not prunable: commits after PR {f.pr.number}'s head")
        else:
            add("prunable", f"clean; PR {f.pr.number} MERGED; no commit after its head",
                f"{me()} prune --repo {q} --yes")
    return f


def analyze_all(top: Path, wts: Sequence[Worktree], base: Registry, prs: PRIndex, opts: Opts) -> list[Facts]:
    def one(wt: Worktree) -> Facts:
        try:
            return analyze(wt, base, prs, opts, wt.path.resolve() == top.resolve())
        except SetupError as e:
            fx = Facts(wt)
            fx.notes.append(f"not analyzed: {e}")
            return fx
    if len(wts) <= 1:
        return [one(w) for w in wts]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(wts))) as ex:
        return list(ex.map(one, wts))


# ----------------------------------------------------------------------------------------------- copies

@dataclass(frozen=True)
class CopyPair:
    external: Path
    repo: str
    source: str                # "external" or "repo": the side that is copied over the other

    @property
    def key(self) -> str:
        return f"{self.external}|{self.repo}"


def copies_config() -> Path:
    return Path(os.environ.get("CUSTODES_COPIES") or Path.home() / ".config" / "custodes" / "copies.toml")


def copies_state(cfg: Path) -> Path:
    """The record of the last sync of every pair (sha256 of the content synced), beside the config."""
    return cfg.with_name(cfg.stem + ".state.json")


def load_copies(cfg: Path) -> list[CopyPair] | None:
    if not cfg.is_file():
        return None
    try:
        data = load_toml(cfg)
    except SetupError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SetupError(f"{cfg}: {e}") from e
    if data.get("schema") != COPIES_SCHEMA:
        raise SetupError(f"{cfg}: schema is {data.get('schema')!r}, expected {COPIES_SCHEMA!r}")
    raw = data.get("copy", [])
    if not isinstance(raw, list):
        raise SetupError(f"{cfg}: [[copy]] must be an array of tables")
    out: list[CopyPair] = []
    for n, item in enumerate(cast("list[object]", raw)):
        ent = cast("dict[str, object]", item) if isinstance(item, dict) else {}
        ext, rp, src = ent.get("external"), ent.get("repo"), ent.get("source")
        if not (isinstance(ext, str) and isinstance(rp, str) and src in ("external", "repo")) or not ext or not rp:
            raise SetupError(f"{cfg}: copy entry {n} needs external, repo and source = \"external\" or \"repo\"")
        out.append(CopyPair(Path(os.path.expanduser(ext)), rp, str(src)))
    return out


def read_or_none(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except OSError:
        return None


def copy_findings(top: Path) -> tuple[list[Finding], list[str]]:
    cfg = copies_config()
    pairs = load_copies(cfg)
    if pairs is None:
        return [], [f"copies config {cfg} absent; copy-drift not checked"]
    out: list[Finding] = []
    branch = current_branch(top)
    for c in pairs:
        if read_or_none(c.external) != read_or_none(top / c.repo):
            src = str(c.external) if c.source == "external" else c.repo
            out.append(Finding("copy-drift", str(top), branch, f"{c.external} differs from {c.repo} (source: {src})",
                               f"{me()} fix --repo {shlex.quote(str(top))}"))
    return out, []


# --------------------------------------------------------------------------------------------- incidents

def record_incident(what: str, fix: str, ref: str, category: str = "E-STALE") -> None:
    """One draft incident in the log (custodes_cert.incidents); never raises, never changes the exit code."""
    try:
        sys.path.insert(0, str(HERE.parent / "python"))
        from custodes_cert import incidents
    except Exception as e:  # noqa: BLE001  (the incident log must never change what git_maint does)
        print(f"git_maint: incident not recorded (cannot import custodes_cert.incidents: {e})", file=sys.stderr)
        return
    if incidents.disabled():
        return
    iid = incidents.safe_add({"phase": "integration", "category": category, "what": what, "fix": fix,
                              "refs": [ref], "reporter": "automatic capture (git_maint)", "source": "git_maint",
                              "draft": True, "cause": "", "prevention": ""})
    if iid:
        print(f"git_maint: draft incident {iid} recorded ({category})")


# --------------------------------------------------------------------------------------------------- fix

def commit_paths(top: Path, paths: Sequence[str], subject: str) -> str | None:
    """Stage exactly `paths` and commit only them (other staged or unstaged work is left as it is); the new sha,
    or None when there was nothing to commit."""
    present = [p for p in paths if (top / p).exists() or tracked(top, p)]
    if not present:
        return None
    r = git(top, "add", "--", *present)
    if r.returncode != 0:
        raise SetupError(f"git add failed: {tail(r.stderr)}")
    staged = [s for s in git_out(top, "diff", "--cached", "--name-only", "--", *present).splitlines() if s]
    if not staged:
        return None
    msg = f"{subject}\n\n" + "\n".join(f"- {s}" for s in staged) + f"\n\n{CO_AUTHOR}\n"
    r = git(top, "commit", "-q", "-m", msg, "--", *staged, extra={HOOK_OFF: "off"})
    if r.returncode != 0:
        raise SetupError(f"git commit failed: {tail(r.stderr or r.stdout)}")
    return git_out(top, "rev-parse", "HEAD")


def fix_generated(top: Path, reg: Registry, label: str, record: bool = True) -> tuple[int, str | None]:
    """Regenerate every stale entry and every entry with uncommitted output, then commit exactly the registered
    paths. (exit code, the commit made or None)."""
    gen = reg.paths()
    changed = changed_paths(top)
    others = [c for c in changed if c not in gen]
    stale, notes = stale_entries(top, reg, tracked_only=True)
    for n in notes:
        print(f"git_maint: note: {n}")
    names = {g.name for g, _ in stale}
    todo = [g for g in reg.entries if g.tracked and (top / g.requires).is_file()
            and (g.name in names or any(p in changed for p in g.paths))]
    if not todo:
        print("git_maint: generated files current")
        return 0, None
    if others:
        print(f"git_maint: uncommitted non-generated changes left as they are: {', '.join(others[:5])}")
    pdf_ok = shutil.which("pdflatex") is not None
    for _ in range(2):         # a second pass for an entry whose input another entry rewrote
        for g in todo:
            argv = expand(g.generate) + ([g.pdf_flag] if g.pdf_flag and not pdf_ok else [])
            r = run(argv, top)
            print(f"git_maint: regenerate {g.name}: {' '.join(argv[1:]) if argv[0] == sys.executable else ' '.join(argv)}"
                  f" -> exit {r.returncode}")
            if r.returncode != 0:
                print(f"git_maint: {g.name} generator failed: {tail(r.stderr or r.stdout)}; nothing committed")
                return 1, None
        todo = [g for g, _ in stale_entries(top, reg, tracked_only=True)[0]]
        if not todo:
            break
    if todo:
        print(f"git_maint: still stale after regeneration: {', '.join(g.name for g in todo)}; nothing committed")
        return 1, None
    sha = commit_paths(top, sorted(gen), FIX_MESSAGE)
    if sha is None:
        print("git_maint: regenerated output equals the committed files; nothing to commit")
        return 0, None
    print(f"git_maint: committed {sha[:12]} \"{FIX_MESSAGE}\" on {current_branch(top) or 'detached HEAD'}")
    if record:
        record_incident(f"generated files stale on {current_branch(top) or 'detached HEAD'} in {top}: "
                        f"{', '.join(sorted(names)) or 'uncommitted generated output'}",
                        f"regenerated and committed by git_maint fix ({label})", sha)
    return 0, sha


def fix_copies(top: Path) -> int:
    cfg = copies_config()
    pairs = load_copies(cfg)
    if pairs is None:
        print(f"git_maint: note: copies config {cfg} absent; copy-drift not checked")
        return 0
    state_p = copies_state(cfg)
    state = cast("dict[str, str]", json.loads(state_p.read_text(encoding="utf-8"))) if state_p.is_file() else {}
    rc, dirty_state = 0, False
    for c in pairs:
        repo_p = top / c.repo
        src, dst = (c.external, repo_p) if c.source == "external" else (repo_p, c.external)
        a, b = read_or_none(src), read_or_none(dst)
        if a is None:
            print(f"git_maint: copy source {src} missing; nothing done")
            rc = 1
            continue
        if a == b:
            if state.get(c.key) != sha256(a):
                state[c.key], dirty_state = sha256(a), True
                print(f"git_maint: {c.repo} and {c.external} agree; sync recorded")
            continue
        last = state.get(c.key)
        if last is None or (b is not None and sha256(b) != last):
            why = "no sync recorded (reconcile by hand once; fix then records it)" if last is None \
                else "the target was edited since the last sync"
            print(f"copy-conflict: {dst} differs from its source {src}: {why}; nothing touched")
            rc = 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(a)
        ref = str(c.external)
        if dst == repo_p:
            sha = commit_paths(top, [c.repo], f"{SYNC_MESSAGE}: {c.repo}")
            ref = sha or ref
        state[c.key], dirty_state = sha256(a), True
        print(f"git_maint: copied {src} -> {dst}" + (f" (commit {ref[:12]})" if dst == repo_p else ""))
        record_incident(f"copy drift: {dst} behind its source {src}", "synced by git_maint fix", ref)
    if dirty_state:
        state_p.parent.mkdir(parents=True, exist_ok=True)
        state_p.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rc


def cmd_fix(top: Path, reg: Registry, only: str, hook: str) -> int:
    if hook and os.environ.get(HOOK_OFF, "").lower() == "off":
        return 0
    op = in_progress(top)
    if op == "rebase" and hook.startswith("post-rewrite") and current_branch(top):
        op = ""    # git runs post-rewrite after the branch is updated and HEAD reattached, before it removes the state
    if op:
        print(f"git_maint: a {op} is in progress in {top}; nothing done")
        return 1
    rc, _ = fix_generated(top, reg, f"hook {hook}" if hook else "manual")
    if only != "generated-stale":
        rc = max(rc, fix_copies(top))
    return rc


# ------------------------------------------------------------------------------------------ rebase-main

def take_main_side(top: Path, path: str) -> None:
    """During a rebase `ours` is the branch being rebased onto (main): keep its version, or its deletion."""
    if git(top, "cat-file", "-e", f":2:{path}").returncode == 0:
        git_out(top, "checkout", "--ours", "--", path)
        git_out(top, "add", "--", path)
    else:
        git_out(top, "rm", "-q", "--", path)


def cmd_rebase_main(top: Path, reg: Registry, fetch: bool) -> int:
    br = current_branch(top)
    if not br:
        print("git_maint: detached HEAD; rebase-main needs a branch")
        return 1
    op = in_progress(top)
    if op:
        print(f"git_maint: a {op} is already in progress; nothing done")
        return 1
    if changed_paths(top, untracked=False):
        print("git_maint: uncommitted changes to tracked files; commit or stash them first. Nothing done")
        return 1
    if fetch:
        r = git(top, "fetch", "-q", reg.remote)
        if r.returncode != 0:
            print(f"git_maint: git fetch {reg.remote} failed: {tail(r.stderr)}")
            return 2
    before = git_out(top, "rev-parse", "HEAD")
    env = {HOOK_OFF: "off", "GIT_EDITOR": "true"}
    gen = reg.paths() | reg.untracked_paths()   # a branch still editing a file main untracked: main's side (deleted)
    first = git(top, "rebase", reg.main_ref, extra=env)
    resolved: list[str] = []
    while in_progress(top) == "rebase":
        conflicted = [c for c in git_out(top, "diff", "--name-only", "--diff-filter=U").splitlines() if c]
        if not conflicted or any(c not in gen for c in conflicted):
            git(top, "rebase", "--abort")
            src = [c for c in conflicted if c not in gen]
            print(f"git_maint: rebase onto {reg.main_ref} aborted: "
                  + (f"source conflicts in {', '.join(src)}; resolve them by hand" if src
                     else f"stopped without a conflict: {tail(first.stderr or first.stdout)}"))
            print(f"git_maint: branch {br} left at {before[:12]}")
            return 1
        for c in conflicted:
            take_main_side(top, c)
            print(f"git_maint: conflict in generated {c}: {reg.main_ref}'s side taken (regenerated below)")
        resolved += conflicted
        step = "--skip" if git(top, "diff", "--cached", "--quiet").returncode == 0 else "--continue"
        git(top, "rebase", step, extra=env)
    if first.returncode != 0 and not resolved:
        print(f"git_maint: git rebase {reg.main_ref} failed: {tail(first.stderr or first.stdout)}")
        return 2
    print(f"git_maint: {br} rebased onto {reg.main_ref}")
    rc, sha = fix_generated(top, reg, "rebase-main", record=not resolved)
    if resolved:
        head = git_out(top, "rev-parse", "HEAD")
        record_incident(f"rebase of {br} onto {reg.main_ref}: conflicts only in generated files "
                        f"({', '.join(sorted(set(resolved)))}); main's side taken and regenerated",
                        "resolved by git_maint rebase-main" + (f", regenerated in {sha[:12]}" if sha else ""), head)
    return rc


# ------------------------------------------------------------------------------------------ publish, prune

def cmd_publish(top: Path, reg: Registry, title: str, body: Path) -> int:
    br = current_branch(top)
    if not br or br == reg.main:
        print(f"git_maint: publish needs a branch other than {reg.main}")
        return 1
    if not body.is_file():
        print(f"git_maint: body file {body} not found")
        return 2
    stale, _ = stale_entries(top, reg)
    blocking = [Finding("generated-stale", str(top), br, d, f"{me()} fix --repo {shlex.quote(str(top))}" if g.tracked
                        else f"repair the generator {g.requires} (its output is gitignored)") for g, d in stale]
    blocking += copy_findings(top)[0]
    if blocking:
        for b in blocking:
            print("\n".join(b.lines()))
        print("git_maint: publish refused: fix the findings above first")
        return 1
    r = git(top, "push", "-u", reg.remote, br)
    print(f"git_maint: git push -u {reg.remote} {br} -> exit {r.returncode}")
    if r.returncode != 0:
        print(tail(r.stderr))
        return 1
    r = run([*gh_argv(), "pr", "create", "--base", reg.main, "--head", br, "--title", title, "--body-file",
             str(body)], top, timeout=120)
    print(f"git_maint: gh pr create -> exit {r.returncode}: {tail(r.stdout or r.stderr)}")
    return 0 if r.returncode == 0 else 1


def cmd_prune(top: Path, reg: Registry, yes: bool) -> int:
    prs = pr_index(top)
    if not prs.available:
        print(f"git_maint: {prs.warning}; nothing pruned")
        return 2
    opts = Opts(frozenset({"prunable"}), reg.behind_main, None)
    facts = analyze_all(top, worktrees(top), reg, prs, opts)
    cands = [f for f in facts if "prunable" in f.kinds()]
    for f in cands:
        print(f"prunable: {f.wt.path} [{f.wt.branch}] PR {f.pr.number if f.pr else '?'} MERGED")
    if not cands:
        print("git_maint: no prunable worktree")
        return 0
    if not yes:
        print("git_maint: dry run; nothing removed (--yes removes the worktrees above; branches are kept)")
        return 0
    rc = 0
    for f in cands:
        again = analyze(f.wt, reg, prs, opts, False)       # re-checked right before removal
        if "prunable" not in again.kinds():
            print(f"git_maint: {f.wt.path} no longer prunable; kept")
            continue
        r = git(top, "worktree", "remove", str(f.wt.path))  # never --force: git refuses a dirty worktree too
        print(f"git_maint: git worktree remove {f.wt.path} -> exit {r.returncode}")
        rc = rc or (0 if r.returncode == 0 else 1)
    return rc


# ------------------------------------------------------------------------------------------------- check

def markdown(facts: Sequence[Facts], extra: Sequence[Finding], notes: Sequence[str]) -> str:
    rows = ["| worktree | branch | PR | ahead / behind main | dirty | findings |", "|---|---|---|---|---|---|"]
    by_kind: dict[str, int] = {k: 0 for k in KINDS}
    for f in facts:
        pr = f"#{f.pr.number} {f.pr.state}" if f.pr else "none"
        ab = f"{f.ahead} / {f.behind}" if f.ahead is not None else "n/a"
        dirty = f"{len(f.changed)} path(s)" if f.changed else "clean"
        kinds = f.kinds() + [x.kind for x in extra if x.path == str(f.wt.path)]
        for k in kinds:
            by_kind[k] += 1
        rows.append(f"| `{f.wt.path}` | {f.wt.branch or '(detached)'} | {pr} | {ab} | {dirty} | "
                    f"{', '.join(kinds) or 'none'} |")
    out = ["# Git inventory", "", f"{len(facts)} worktrees, read-only (`git_maint.py check --all-worktrees`).", "",
           "## Counts by kind", "", "| kind | worktrees |", "|---|---|"]
    out += [f"| {k} | {n} |" for k, n in by_kind.items()]
    out += ["", f"Worktrees with no finding: {sum(1 for f in facts if not f.findings)}.", "", "## Worktrees", ""]
    out += rows
    if notes:
        out += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(out) + "\n"


def cmd_check(top: Path, base: Registry, opts: Opts, all_wt: bool, as_json: bool, md: Path | None) -> int:
    wts = worktrees(top)
    if not all_wt:
        wts = [w for w in wts if w.path.resolve() == top.resolve()] or [Worktree(top)]
    prs = pr_index(top) if opts.kinds & {"no-pr", "prunable"} or md else PRIndex(False, warning="")
    notes = [f"warning: {prs.warning}"] if prs.warning else []
    facts = analyze_all(top, wts, base, prs, opts)
    extra: list[Finding] = []
    if "copy-drift" in opts.kinds:
        extra, cnotes = copy_findings(top)
        notes += cnotes
    found = [x for f in facts for x in f.findings] + extra
    notes += [f"{f.wt.path}: {n}" for f in facts for n in f.notes]
    if as_json:
        print(json.dumps({"findings": [x.__dict__ for x in found], "notes": notes,
                          "worktrees": [{"path": str(f.wt.path), "branch": f.wt.branch, "ahead": f.ahead,
                                         "behind": f.behind, "dirty": len(f.changed),
                                         "pr": f.pr.__dict__ if f.pr else None, "kinds": f.kinds()}
                                        for f in facts]}, indent=1))
    else:
        for x in found:
            print("\n".join(x.lines()))
        for n in notes:
            print(f"note: {n}")
        print(f"git_maint check: {len(found)} finding(s) in {len(facts)} worktree(s)")
    if md is not None:
        md.write_text(markdown(facts, extra, notes), encoding="utf-8")
    return 1 if found else 0


PREFLIGHT_KINDS = frozenset({"generated-stale", "unpushed", "no-pr"})


def preflight_warnings(repo: Path) -> list[str]:
    """generated-stale, unpushed and no-pr of the checkout at `repo`, as warning lines for the runner's preflight.
    Never raises: a setup problem is itself one warning line. A clean checkout gives []."""
    try:
        top = toplevel(repo)
        reg = registry_for(top, None)
        prs = pr_index(top)
        wt = next((w for w in worktrees(top) if w.path.resolve() == top.resolve()), Worktree(top))
        facts = analyze(wt, reg, prs, Opts(PREFLIGHT_KINDS, reg.behind_main, None), True)
    except SetupError as e:
        return [f"WARN git_maint: not checked ({e})"]
    out = [f"WARN {x.kind}: {x.detail} (resolve: {x.resolve})" for x in facts.findings]
    if prs.warning:
        out.append(f"WARN git_maint: {prs.warning}")
    return out


# -------------------------------------------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=".", help="a path inside the checkout (default: the current directory)")
    common.add_argument("--registry", help=f"the generated-files registry (default: <top>/{REGISTRY_REL})")
    c = sub.add_parser("check", parents=[common])
    c.add_argument("--all-worktrees", action="store_true")
    c.add_argument("--kinds", help="comma-separated subset of: " + ",".join(KINDS))
    c.add_argument("--behind", type=int, help="behind-main limit (default: the registry's behind_main, else 20)")
    c.add_argument("--json", action="store_true")
    c.add_argument("--markdown", help="also write the inventory table to this file")
    c.add_argument("--preflight", action="store_true",
                   help="warnings only (generated-stale, unpushed, no-pr of this checkout); always exit 0")
    f = sub.add_parser("fix", parents=[common])
    f.add_argument("--only", choices=("generated-stale",))
    f.add_argument("--hook", default="", help="the git hook running this (post-rewrite, post-merge)")
    rb = sub.add_parser("rebase-main", parents=[common])
    rb.add_argument("--no-fetch", action="store_true")
    pb = sub.add_parser("publish", parents=[common])
    pb.add_argument("--title", required=True)
    pb.add_argument("--body", required=True)
    pr = sub.add_parser("prune", parents=[common])
    pr.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check" and a.preflight:
        for line in preflight_warnings(Path(cast("str", a.repo)).resolve()):
            print(line)
        return 0
    try:
        top = toplevel(Path(cast("str", a.repo)).resolve())
        override = Path(cast("str", a.registry)).resolve() if a.registry else None
        reg = registry_for(top, override)
        cmd = cast("str", a.cmd)
        if cmd == "check":
            kinds_arg = cast("str | None", a.kinds)
            kinds = frozenset(k.strip() for k in kinds_arg.split(",") if k.strip()) if kinds_arg else frozenset(KINDS)
            bad = sorted(kinds - set(KINDS))
            if bad:
                raise SetupError(f"unknown kind(s): {', '.join(bad)}")
            behind = cast("int | None", a.behind)
            opts = Opts(kinds, reg.behind_main if behind is None else behind, override)
            md = cast("str | None", a.markdown)
            return cmd_check(top, reg, opts, bool(a.all_worktrees), bool(a.json), Path(md) if md else None)
        if cmd == "fix":
            return cmd_fix(top, reg, cast("str | None", a.only) or "", cast("str", a.hook))
        if cmd == "rebase-main":
            return cmd_rebase_main(top, reg, not a.no_fetch)
        if cmd == "publish":
            return cmd_publish(top, reg, cast("str", a.title), Path(cast("str", a.body)))
        return cmd_prune(top, reg, bool(a.yes))
    except SetupError as e:
        print(f"git_maint: setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
