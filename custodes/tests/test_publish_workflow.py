"""The jobs of .github/workflows/pypi.yml between a published GitHub release and the package index, run as they are
written. tests/test_release_publish_gate.py and tests/test_owner_signoff.py only ask whether certain words are in the
file. Here the shell steps of a job run in a clone of a toy checkout at its tag. `gh` is a stand-in that hands out the
files of a folder; its calls and those of the check are written down. Nothing is sent anywhere and the upload action
itself is not run: what lies in dist/ after the last shell step is what the action would be given."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.test_release_publish_gate import (  # noqa: E402  (puts python/ on the path too)
    REPO, WARM, World, git, needs_ssh,
    w)  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
from custodes_cert import releasegate as rg  # noqa: E402

YML = (REPO / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
JOBS = ("release-decision", "publish")      # each checks alone: the upload does not rely on what the first job saw
UPLOAD = "pypa/gh-action-pypi-publish@"
TAG = "v0.1.8.2"
GH = """import fnmatch, os, shutil, sys
a, rel = sys.argv[1:], os.environ["ASSETS"]
names = sorted(os.listdir(rel))
if a[:2] == ["release", "view"]:
    print("\\n".join(names))
else:
    assert a[:2] == ["release", "download"], a
    pats = [a[i + 1] for i, x in enumerate(a) if x == "-p"]
    hits = [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in pats)]
    for n in hits:
        shutil.copy(os.path.join(rel, n), a[a.index("-D") + 1])
    sys.exit(None if hits else "no assets match the file pattern")
"""


def job(name: str) -> str:
    return re.split(r"^  (?=\S)", YML.split(f"\n  {name}:\n", 1)[1], maxsplit=1, flags=re.M)[0]


def steps(name: str) -> list[dict[str, str]]:
    """The steps of one job, in order, each as key and text; a `run: |` block without its indentation."""
    out: list[dict[str, str]] = []
    for text in re.split(r"^      - ", job(name).split("    steps:\n", 1)[1], flags=re.M)[1:]:
        parts = re.split(r"^(?: {8})?([\w-]+):", text, flags=re.M)[1:]
        out.append({k: textwrap.dedent(v.removeprefix(" |\n")).strip() for k, v in zip(parts[::2], parts[1::2])})
    return out


class Release:
    """The checkout of `w` with the package of this repository in it, tagged, and a folder of release assets."""

    def __init__(self, w: World, tmp: Path) -> None:  # noqa: F811
        self.w, self.tmp, self.assets = w, tmp, tmp / "assets"
        shutil.copytree(REPO / "python/custodes_cert", w.root / "python/custodes_cert",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (w.root / "rust").mkdir()
        for rel, text in (("pyproject.toml", f'version = "{TAG[1:]}"\n'), ("LICENSE.md", ""), ("rust/LICENSE.md", "")):
            (w.root / rel).write_text(text, encoding="utf-8")
        git(w.root, "add", "-A")
        git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "package")
        git(w.root, "tag", TAG)
        w.commit = git(w.root, "rev-parse", "HEAD")
        self.bin = tmp / "bin"
        self.bin.mkdir()
        (tmp / "gh.py").write_text(GH, encoding="utf-8")
        for name, args in (("gh", f'"{sys.executable}" "{tmp / "gh.py"}"'), ("python3", f'"{sys.executable}"')):
            text = f'#!/bin/sh\necho "{name} $*" >> "$CALLS"\nexec {args} "$@"\n'
            (self.bin / name).write_text(text, encoding="utf-8")
            (self.bin / name).chmod(0o755)

    def attach(self, *decision: Path) -> dict[str, bytes]:
        """Makes the release as tools/release_attach.py does, of the decision files and the dists. Returns the dists."""
        shutil.rmtree(self.assets, ignore_errors=True)
        self.assets.mkdir()
        dists = [*self.w.dists.iterdir()]
        for p in (*decision, *dists):
            shutil.copy(p, self.assets)
        return {p.name: p.read_bytes() for p in dists}

    def run(self, name: str, tag: str = TAG) -> tuple[int, dict[str, bytes] | None, list[str]]:
        """(status, the files in dist/, the calls of gh and python3) of one job. As on GitHub, each `run:` is a
        `bash -e` of its own and the first one that fails ends the job."""
        here = self.tmp / f"job-{name}"
        shutil.rmtree(here, ignore_errors=True)
        (here / "tmp").mkdir(parents=True)
        git(self.tmp, "clone", "-q", "--depth", "1", "--branch", TAG, self.w.root.as_uri(), str(here / "co"))
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "HOME": str(here / "tmp"), "TAG": tag,
               "RUNNER_TEMP": str(here / "tmp"), "ASSETS": str(self.assets), "CALLS": str(here / "calls"),
               "GITHUB_EVENT_NAME": "release", "GITHUB_OUTPUT": str(here / "output"), "PYTHONDONTWRITEBYTECODE": "1"}
        status = 0
        for text in [s["run"] for s in steps(name) if "run" in s]:
            status = subprocess.run(["bash", "-e", "-c", text], cwd=here / "co", env=env, check=False,
                                    capture_output=True, stdin=subprocess.DEVNULL).returncode
            if status:
                break
        dist = here / "co" / "dist"
        calls = (here / "calls").read_text(encoding="utf-8").splitlines() if (here / "calls").is_file() else []
        return status, {p.name: p.read_bytes() for p in dist.iterdir()} if dist.is_dir() else None, calls


@pytest.fixture
def r(w: World, tmp_path: Path) -> Release:  # noqa: F811
    return Release(w, tmp_path)


def test_no_step_can_pass_over_a_refusal() -> None:
    """GitHub ends a job at the first step that fails, and a step at the first command that fails, unless the file says
    otherwise. Behind the checkout of the tag come shell steps only, and in the publish job the one upload of the
    file, last and with its defaults: it takes dist/. Both jobs run for a published release only."""
    assert "defaults:" not in YML and "continue-on-error" not in YML and YML.count(UPLOAD) == 1
    released = "    if: needs.preflight.outputs.release == 'true' && github.event_name == 'release'\n"
    for name in JOBS:
        assert released in job(name).split("    steps:\n")[0], name
        checkout, *rest = steps(name)
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"] == "ref: refs/tags/${{ github.event.release.tag_name }}"
        if name == "publish":
            upload = rest.pop()
            assert list(upload) == ["uses"] and upload["uses"].startswith(UPLOAD), upload
        for s in rest:
            assert set(s) == {"name", "env", "run"} and "TAG: ${{ github.event.release.tag_name }}" in s["env"], s


@needs_ssh
@pytest.mark.parametrize("code", [0, 5])
def test_release_reaches_the_upload_as_it_was_checked(r: Release, code: int) -> None:
    r.w.write(mode=WARM, exit_code=code)
    dists = r.attach(*r.w.rel.iterdir())
    for name in JOBS:
        status, uploaded, calls = r.run(name)
        assert (status, uploaded) == (0, dists if name == "publish" else None)
        # fetched by the beginning of the name that the check goes by, and nothing is fetched after the check
        assert calls[-2].endswith(f"/rel/dists -p {rg.UPLOAD_PREFIX}*"), calls
        assert calls[-1].startswith("python3 -m custodes_cert.releasegate verify "), calls


@needs_ssh
@pytest.mark.parametrize("wrong", ["REFUSE", "changed wheel", "one more wheel", "another ending", "no decision"])
def test_both_jobs_stop_at_a_refusal(r: Release, wrong: str) -> None:
    r.w.write(decision="REFUSE" if wrong == "REFUSE" else "RELEASE")
    decision = [p for p in r.w.rel.iterdir() if wrong != "no decision"]
    dists = r.attach(*decision)
    name = {"changed wheel": next(n for n in dists if n.endswith(".whl")),
            "one more wheel": "custodiet_scientiam-9-py3-none-any.whl",
            "another ending": "custodiet_scientiam-9.zip"}.get(wrong)
    if name:
        (r.assets / name).write_bytes(b"not signed")
    status = 1 if wrong == "no decision" else 2       # gh finds no receipt.json; in the other cases the check refuses
    assert r.run("release-decision")[0] == status
    assert r.run("publish")[:2] == (status, None)


@needs_ssh
@pytest.mark.parametrize("case", ["good", "another tree", "another ending"])
def test_both_jobs_in_the_sign_off_mode(r: Release, case: str) -> None:
    tree = "0" * 40 if case == "another tree" else rg.tree_of(r.w.root, r.w.commit)
    manifest = r.tmp / rg.OWNER_SIGNOFF_FILE
    manifest.write_text(json.dumps(rg.owner_signoff_manifest(TAG[1:], tree, r.w.dists)), encoding="utf-8")
    dists = r.attach(manifest)
    if case == "another ending":
        (r.assets / f"custodiet_scientiam-{TAG[1:]}.zip").write_bytes(b"in no list")
    status, uploaded = (0, dists) if case == "good" else (2, None)
    assert r.run("release-decision")[0] == status
    assert r.run("publish")[:2] == (status, uploaded)


@needs_ssh
def test_tag_must_carry_the_package_version(r: Release) -> None:
    r.attach()
    assert (r.run("preflight")[0], r.run("preflight", "v9.9.9")[0]) == (0, 1)
