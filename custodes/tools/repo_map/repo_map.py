#!/usr/bin/env python3
"""Generate REPO_MAP.md and REPO_MAP.pdf: a navigable map of a repository with one-line descriptions.

Usage:
  repo_map.py ROOT [--mode git|fs] [--title TITLE] [--check] [--no-pdf]

  --mode git   map the files git tracks under ROOT (default when ROOT is inside a git work tree)
  --mode fs    map the folder on disk, skipping virtual environments, caches and build output
  --check      do not write; exit 1 if REPO_MAP.md is missing or stale (for CI)
  --no-pdf     write only REPO_MAP.md
  --source-sha SHA  state the commit id SHA in the Markdown and the PDF (CI); omitted: no commit id

Descriptions are read from the files themselves: a directory's README (first heading or line), a
Python module docstring, a LaTeX \\title, a Lean `/-!` module doc, a Markdown first heading, or a
leading comment in shell/TOML/YAML files. Output is deterministic (no dates; a commit id only when --source-sha is given), so
regenerating an unchanged tree gives byte-identical Markdown. The PDF is rebuilt only when the
Markdown changes. Standard library only; the PDF needs pdflatex.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from typing import Literal

MAP_MD, MAP_PDF = "REPO_MAP.md", "REPO_MAP.pdf"
MAX_DEPTH = 4          # directory levels shown before collapsing
MAX_FILES = 30         # files listed per directory before "and N more"
COLLAPSE_OVER = 150    # a directory holding more files than this (recursively) is summarised
SKIP_DIRS = {".git", "__pycache__", ".lake", "node_modules", ".pytest_cache", ".mypy_cache",
             ".ipynb_checkpoints", ".hypothesis", ".work", "target", ".tox", ".cache", ".vs"}
SKIP_DIR_PREFIX = (".venv", "venv")
SKIP_FILE_RE = re.compile(r"(:Zone\.Identifier|\.pyc|\.aux|\.log|\.out|\.toc|\.bbl|\.blg|\.synctex\.gz|~)$")
SELF_FILES = {MAP_MD, MAP_PDF}

RowKind = Literal["file", "dir", "more"]
Row = tuple[RowKind, int, str, str]  # (kind, depth, label, description)


# ---------------------------------------------------------------- file listing
def list_git(root: str) -> list[str]:
    # Inside a git hook GIT_DIR is set, and git then takes the current directory as the top of the
    # work tree, so a subfolder would list the whole repository. Drop GIT_DIR/GIT_WORK_TREE and let git
    # discover the repository from `root`; GIT_INDEX_FILE is kept, so a pre-commit hook still sees the
    # index being committed.
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE")}
    out = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-z", "--", "."], cwd=root,
                         capture_output=True, check=True, env=env).stdout
    return sorted(p for p in out.decode("utf-8", "replace").split("\0") if p)


def list_fs(root: str) -> list[str]:
    files: list[str] = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith(SKIP_DIR_PREFIX))
        for f in fns:
            if SKIP_FILE_RE.search(f):
                continue
            full = os.path.join(dp, f)
            if os.path.islink(full) and not os.path.exists(full):
                continue
            files.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return sorted(files)


# ---------------------------------------------------------------- descriptions
def _clean(s: str, limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", s).strip().strip("#").strip()
    s = re.sub(r"[*_`]{1,2}", "", s)
    return s if len(s) <= limit else s[: limit - 3].rstrip() + "..."


def describe(path: str) -> str:
    """One-line description read from the file, or '' if none is found."""
    try:
        if os.path.getsize(path) > 2_000_000:
            return ""
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(6000)
    except OSError:
        return ""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        m = re.match(r'(?:\s*#[^\n]*\n)*\s*[rubRUB]*("""|\'\'\')\s*(.+?)(?:\n\s*\n|\1)', head, re.S)
        if m:
            return _clean(m.group(2).split("\n\n")[0])
    if ext in (".md", ".markdown"):
        for ln in head.splitlines():
            if ln.startswith("#"):
                return _clean(ln)
    if ext == ".tex":
        m = re.search(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", head)
        if m:
            return _clean(re.sub(r"\\[a-zA-Z]+\*?|[{}]", " ", m.group(1)))
    if ext == ".lean":
        m = re.search(r"/-!\s*(.+?)-/", head, re.S)
        if m:
            first = [l for l in m.group(1).splitlines() if l.strip()]
            if first:
                return _clean(first[0])
    if ext in (".sh", ".toml", ".yml", ".yaml", ".cfg", ".ini") or os.path.basename(path) in ("Makefile",):
        for ln in head.splitlines():
            if ln.startswith("#!"):
                continue
            if ln.strip().startswith("#"):
                return _clean(ln.strip().lstrip("#"))
            if ln.strip():
                break
    if ext in (".rs", ".js", ".mjs", ".ts"):
        for ln in head.splitlines():
            s = ln.strip()
            if s.startswith(("//!", "///", "//")):
                return _clean(s.lstrip("/!").strip())
            if s:
                break
    return ""


def dir_description(root: str, d: str, files_in_dir: set[str]) -> str:
    for name in ("README.md", "README.rst", "README.txt", "README"):
        if name in files_in_dir:
            return describe(os.path.join(root, d, name))
    return ""


# ---------------------------------------------------------------- tree
class Node:
    __slots__ = ("name", "dirs", "files", "count")

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.dirs: dict[str, Node] = {}
        self.files: list[str] = []
        self.count: int = 0


def build_tree(paths: list[str]) -> Node:
    top = Node("")
    for p in paths:
        parts = p.split("/")
        n = top
        n.count += 1
        for part in parts[:-1]:
            n = n.dirs.setdefault(part, Node(part))
            n.count += 1
        n.files.append(parts[-1])
    return top


def render(root: str, tree: Node, title: str, mode: str) -> tuple[list[Row], str]:
    """Return a list of (kind, depth, label, description) rows plus the Markdown text."""
    rows: list[Row] = []

    def emit(node: Node, rel: str, depth: int) -> None:
        files = [f for f in sorted(node.files) if not (depth == 0 and f in SELF_FILES)]
        shown = files[:MAX_FILES]
        for f in shown:
            rows.append(("file", depth, f, describe(os.path.join(root, rel, f))))
        if len(files) > len(shown):
            rows.append(("more", depth, f"... and {len(files) - len(shown)} more files", ""))
        for dname in sorted(node.dirs):
            child = node.dirs[dname]
            crel = f"{rel}/{dname}" if rel else dname
            desc = dir_description(root, crel, set(child.files))
            label = f"{dname}/"
            if child.count > COLLAPSE_OVER or depth + 1 >= MAX_DEPTH:
                rows.append(("dir", depth, label, _join(desc, f"{_files(child.count)}, not expanded")))
                continue
            rows.append(("dir", depth, label, _join(desc, _files(child.count))))
            emit(child, crel, depth + 1)

    emit(tree, "", 0)
    md = [f"# {title}", "",
          "*Generated by `tools/repo_map/repo_map.py`; do not edit by hand. Descriptions are read from "
          "each file (README, docstring, title or leading comment); an entry with no description has none "
          f"in its file. Source: {'files tracked by git' if mode == 'git' else 'the folder on disk, without virtual environments, caches and build output'}. "
          f"Directories with more than {COLLAPSE_OVER} files, or deeper than {MAX_DEPTH} levels, are summarised.*",
          "", f"{tree.count - sum(1 for f in tree.files if f in SELF_FILES)} files in total.", ""]
    for kind, depth, label, desc in rows:
        pad = "  " * depth
        name = f"**{label}**" if kind == "dir" else (f"`{label}`" if kind == "file" else f"*{label}*")
        md.append(f"{pad}- {name}" + (f": {desc}" if desc else ""))
    md.append("")
    return rows, "\n".join(md)


def _files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def _join(a: str, b: str) -> str:
    return f"{a} ({b})" if a else b


# ---------------------------------------------------------------- PDF
def _tex(s: str) -> str:
    s = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in s)  # pdflatex: ASCII only; names keep their shape
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "<": r"\textless{}", ">": r"\textgreater{}"}
    return "".join(rep.get(ch, ch) for ch in s)


def write_pdf(rows: list[Row], title: str, mode: str, total: int, out_path: str, note: str | None = None) -> None:
    """Render `rows` to `out_path`. `note` replaces the italic header line (tools/audit/feature_audit.py)."""
    body: list[str] = []
    for kind, depth, label, desc in rows:
        indent = f"{depth * 1.1:.1f}em"
        if kind == "dir":
            name = r"\textbf{\texttt{" + _tex(label) + "}}"
        elif kind == "file":
            name = r"\texttt{" + _tex(label) + "}"
        else:
            name = r"\emph{" + _tex(label) + "}"
        line = name + ((r" \quad {\small " + _tex(desc) + "}") if desc else "")
        body.append(r"\par\noindent\hangindent=" + f"{depth * 1.1 + 1.5:.1f}em" + r"\hspace*{" + indent + "}" + line)
    head = (r"Generated by tools/repo\_map/repo\_map.py; do not edit by hand. Source: %s. %d files."
            % ("files tracked by git" if mode == "git" else "the folder on disk", total)) if note is None else _tex(note)
    src = (r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[margin=0.8in]{geometry}\usepackage{microtype}
\usepackage[colorlinks=true]{hyperref}
\hypersetup{pdftitle={%s},pdfauthor={Sam Leizerman}}
\pdftrailerid{}
\setlength{\parskip}{1.5pt}\sloppy
\begin{document}
{\Large\bfseries %s\par}\medskip
{\small\itshape %s\par}\bigskip
""" % (_tex(title), _tex(title), head)
           + "\n".join(body) + "\n\\end{document}\n")
    env = dict(os.environ, SOURCE_DATE_EPOCH="0", FORCE_SOURCE_DATE="1")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "map.tex"), "w", encoding="ascii") as fh:
            fh.write(src)
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "map.tex"],
                               cwd=d, capture_output=True, text=True, env=env)
            if r.returncode:
                sys.stderr.write(r.stdout[-2500:])
                raise SystemExit("repo_map: pdflatex failed")
        with open(os.path.join(d, "map.pdf"), "rb") as src_fh, open(out_path, "wb") as dst:
            dst.write(src_fh.read())


# ---------------------------------------------------------------- main
def sha_arg(v: str) -> str:
    """A full lowercase hex commit id (--source-sha): the commit the generated file states it was built from."""
    if not re.fullmatch(r"[0-9a-f]{40}", v):
        raise argparse.ArgumentTypeError(f"not a 40-hex-digit commit id: {v!r}")
    return v


def stamp_md(md: str, sha: str) -> str:
    """Insert the source commit line under the title (R039: published copies state the commit they were built from)."""
    title, blank, rest = md.split("\n", 2)
    return f"{title}\n{blank}\nSource commit: `{sha}`\n\n{rest}"


def main() -> int:
    # __doc__ is None under `python -OO`; the bare .split crashed there before argument parsing.
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--mode", choices=("git", "fs"))
    ap.add_argument("--title")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--source-sha", type=sha_arg,
                    help="state this commit id in the output (CI); without it the output has no commit id")
    a = ap.parse_args()
    source_sha: str | None = a.source_sha
    root_arg: str = a.root
    mode_arg: str | None = a.mode
    title_arg: str | None = a.title
    check: bool = a.check
    no_pdf: bool = a.no_pdf
    root = os.path.abspath(root_arg)
    mode = mode_arg or ("git" if subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root,
                                               capture_output=True).returncode == 0 else "fs")
    paths = list_git(root) if mode == "git" else list_fs(root)
    paths = [p for p in paths if p not in SELF_FILES]
    title = title_arg or f"Repository map: {os.path.basename(root)}"
    tree = build_tree(paths)
    rows, md = render(root, tree, title, mode)
    if source_sha:
        md = stamp_md(md, source_sha)
    md_path, pdf_path = os.path.join(root, MAP_MD), os.path.join(root, MAP_PDF)
    old = open(md_path, encoding="utf-8").read() if os.path.exists(md_path) else None
    if check:
        if old != md:
            print(f"repo_map: {MAP_MD} is stale; run tools/repo_map/repo_map.py {root_arg}", file=sys.stderr)
            return 1
        print(f"repo_map: {MAP_MD} is current")
        return 0
    changed = old != md
    if changed:
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(md)
    if not no_pdf and (changed or not os.path.exists(pdf_path)):
        note = (f"Generated by tools/repo_map/repo_map.py; do not edit by hand. Source: files tracked by git at commit "
                f"{source_sha}. {tree.count} files.") if source_sha else None
        write_pdf(rows, title, mode, tree.count, pdf_path, note=note)
    print(f"repo_map: {'updated' if changed else 'unchanged'} ({tree.count} files, {mode} mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
