"""The jobs of .github/workflows/pypi.yml between a published GitHub release and the package index, run as they are
written. tests/test_release_publish_gate.py and tests/test_owner_signoff.py only ask whether certain words are in the
file. Here the shell steps of a job run in a clone of a toy checkout at its tag. `gh` is a stand-in that hands out the
files of a folder; its calls and those of the check are written down. Nothing is sent anywhere and the upload action
itself is not run: what lies in dist/ after the last shell step is what the action would be given.

A file that the tag's commit holds under the name of a build must not leave with the checked or built ones: not in the
publish job, not in the two jobs that build the wheels and the sdist, and not in custodes-release.yml, which packs the
command line programs."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.test_release_publish_gate import (  # noqa: E402  (puts python/ on the path too)
    REPO, WARM, World, git, needs_ssh,
    w)  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
from custodes_cert import release_pin, releasegate as rg  # noqa: E402

YML = (REPO / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
PROGRAMS_YML = (REPO / ".github" / "workflows" / "custodes-release.yml").read_text(encoding="utf-8")
JOBS = ("release-decision", "publish")      # each checks alone: the upload does not rely on what the first job saw
UPLOAD = "pypa/gh-action-pypi-publish@"
TAG = "v0.1.8.2"
PIN_LINE = "RELEASE_KEY_PIN: ${{ vars.RELEASE_KEY_PIN }}"     # a setting of the repository, not a file of it
GH = """import fnmatch, os, shutil, sys
a, rel = sys.argv[1:], os.environ["ASSETS"]
names = sorted(os.listdir(rel))
if a[:2] == ["release", "view"]:
    print("\\n".join(names))
elif a[:2] == ["release", "upload"]:
    for p in a[3:]:
        p.startswith("--") or shutil.copy(p, rel)
else:
    assert a[:2] == ["release", "download"], a
    pats = [a[i + 1] for i, x in enumerate(a) if x == "-p"]
    hits = [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in pats)]
    for n in hits:
        shutil.copy(os.path.join(rel, n), a[a.index("-D") + 1])
    sys.exit(None if hits else "no assets match the file pattern")
"""


def job(name: str, yml: str = YML) -> str:
    return re.split(r"^  (?=\S)", yml.split(f"\n  {name}:\n", 1)[1], maxsplit=1, flags=re.M)[0]


def header(name: str) -> list[str]:
    """What stands before the steps of one job, line by line and without the comments."""
    lines = [re.sub(r"(^|\s+)#.*", "", ln) for ln in job(name).split("    steps:\n")[0].splitlines()]
    return [ln.removeprefix("    ") for ln in lines if ln]


def steps(name: str, yml: str = YML) -> list[dict[str, str]]:
    """The steps of one job, in order, each as key and text; a `run: |` block without its indentation."""
    text = job(name, yml).split("    steps:\n", 1)[1]
    dash = text[:text.index("- ")]          # the two files indent their steps differently
    out: list[dict[str, str]] = []
    for step in re.split(rf"^{dash}- ", text, flags=re.M)[1:]:
        parts = re.split(rf"^(?:{dash}  )?([\w-]+):", step, flags=re.M)[1:]
        out.append({k: textwrap.dedent(v.removeprefix(" |\n")).strip() for k, v in zip(parts[::2], parts[1::2])})
    return out


class Release:
    """The checkout of `w` with the package of this repository in it, tagged, and a folder of release assets."""

    def __init__(self, w: World, tmp: Path) -> None:  # noqa: F811
        self.w, self.tmp, self.assets = w, tmp, tmp / "assets"
        shutil.copytree(REPO / "python/custodes_cert", w.root / "python/custodes_cert",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (w.root / "rust").mkdir()
        version = f'min_version = "9.9.9"\nversion = "{TAG[1:]}"\n'       # the line above the version does not count
        for rel, text in (("pyproject.toml", version), ("LICENSE.md", ""), ("rust/LICENSE.md", "")):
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

    def run(self, name: str, tag: str = TAG, *,
            pin: str | None = None) -> tuple[int, dict[str, bytes] | None, list[str]]:
        """(status, the files in dist/, the calls of gh and python3) of one job. As on GitHub, each `run:` is a
        `bash -e` of its own and the first one that fails ends the job. `pin`: the value of
        the repository variable, by default the fingerprint of the toy release key. The machine holds no pin file."""
        here = self.tmp / f"job-{name}"
        shutil.rmtree(here, ignore_errors=True)
        (here / "tmp").mkdir(parents=True)
        git(self.tmp, "clone", "-q", "--depth", "1", "--branch", TAG, self.w.root.as_uri(), str(here / "co"))
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "HOME": str(here / "tmp"), "TAG": tag,
               "RUNNER_TEMP": str(here / "tmp"), "ASSETS": str(self.assets), "CALLS": str(here / "calls"),
               "GITHUB_EVENT_NAME": "release", "GITHUB_OUTPUT": str(here / "output"), "PYTHONDONTWRITEBYTECODE": "1"}
        value = release_pin.read_pin(Path(os.environ[release_pin.PIN_ENV])) if pin is None else pin
        status = 0
        for s in [s for s in steps(name) if "run" in s]:
            given = {"RELEASE_KEY_PIN": value} if PIN_LINE in s.get("env", "").splitlines() else {}
            status = subprocess.run(["bash", "-e", "-c", s["run"]], cwd=here / "co", env=env | given, check=False,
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
    assert "\n  release:\n    types: [published]\n" in YML.split("\njobs:\n")[0]
    released = "if: needs.preflight.outputs.release == 'true' && github.event_name == 'release'"
    runner = "runs-on: ubuntu-24.04"
    assert header("release-decision") == ["needs: preflight", released, runner]
    # the owner's approval of the environment pypi is the only authorization in the sign-off mode
    assert header("publish") == [released, "needs: [preflight, release-decision]", runner, "environment: pypi",
                                 "permissions:", "  contents: read", "  id-token: write"]
    env = {"TAG: ${{ github.event.release.tag_name }}", "GH_TOKEN: ${{ github.token }}"}
    for name in JOBS:
        assert all(re.fullmatch(r"\S+@[0-9a-f]{40} # v\S+", s["uses"]) for s in steps(name) if "uses" in s), name
        checkout, *rest = steps(name)
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"] == "ref: refs/tags/${{ github.event.release.tag_name }}"
        if name == "publish":
            upload = rest.pop()
            assert list(upload) == ["uses"] and upload["uses"].startswith(UPLOAD), upload
        for s in rest:
            assert set(s) == {"name", "env", "run"} and "TAG: " in s["env"], s
            own = {PIN_LINE} if s["name"].startswith("verify ") else set[str]()
            assert own <= {ln.strip() for ln in s["env"].splitlines()} <= env | own, s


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
@pytest.mark.parametrize("pin", ["", " ", "SHA256:" + "A" * 43, "not a fingerprint", "two", "$(touch ran)"])
def test_signed_release_is_refused_without_the_right_pin(r: Release, pin: str) -> None:
    """The variable unset (GitHub hands on an empty text), another key's, unreadable, or two at once: both jobs refuse
    a signed release that is in order. The text is data to the shell. No fingerprint stands in the file itself."""
    assert "SHA256:" + "A" * 43 not in YML and not re.search(r"SHA256:[A-Za-z0-9+/]{43}", YML)
    if pin == "two":
        good = release_pin.read_pin(Path(os.environ[release_pin.PIN_ENV]))
        pin = f"{good}\n{good}"
    r.w.write()             # the receipt of the tagged commit; the one that the fixture made is of an older commit
    r.attach(*r.w.rel.iterdir())
    for name in JOBS:
        assert r.run(name)[0] == 0          # the control: with the right pin nothing refuses this release
        assert r.run(name, pin=pin)[:2] == (2, None)
        assert not (r.tmp / f"job-{name}" / "co" / "ran").exists()


@needs_ssh
@pytest.mark.parametrize("wrong", ["REFUSE", "changed wheel", "one more wheel", "another ending", "no decision",
                                   "files of another version", "a wheel of another version beside the right one"])
def test_both_jobs_stop_at_a_refusal(r: Release, wrong: str) -> None:
    for p in [*r.w.dists.iterdir()]:        # what the release run is given, and signs
        if wrong == "files of another version":
            p.rename(p.with_name(p.name.replace(TAG[1:], "0.1.8.3")))
        elif wrong == "a wheel of another version beside the right one" and p.suffix == ".whl":
            p.with_name(p.name.replace(TAG[1:], "0.1.8.3")).write_bytes(b"older")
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
    assert r.run("release-decision", pin="")[0] == status       # this mode reads no signature and no pin
    assert r.run("publish", pin="")[:2] == (status, uploaded)


@needs_ssh
@pytest.mark.parametrize("mode", ["signed", "sign-off"])
@pytest.mark.parametrize("tracked", ["a folder", "a link to a folder"])
def test_what_the_commit_holds_in_dist_is_not_uploaded(r: Release, mode: str, tracked: str) -> None:
    """The upload action takes all of dist/ in the checkout of the tag. The check does not see what is tracked there."""
    folder = r.w.root / ("dist" if tracked == "a folder" else "builds")
    folder.mkdir()
    (folder / f"custodiet_scientiam-{TAG[1:]}-cp313-cp313-win_amd64.whl").write_bytes(b"in no list")
    if folder.name != "dist":
        (r.w.root / "dist").symlink_to(folder.name)
    git(r.w.root, "add", "-A", "-f")
    git(r.w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "a build is tracked")
    git(r.w.root, "tag", "-f", TAG)
    r.w.commit = git(r.w.root, "rev-parse", "HEAD")
    r.w.write()
    decision = [*r.w.rel.iterdir()]
    if mode == "sign-off":
        decision = [r.tmp / rg.OWNER_SIGNOFF_FILE]
        manifest = rg.owner_signoff_manifest(TAG[1:], rg.tree_of(r.w.root, r.w.commit), r.w.dists)
        decision[0].write_text(json.dumps(manifest), encoding="utf-8")
    dists = r.attach(*decision)
    assert r.run("release-decision")[0] == 0
    assert r.run("publish")[:2] == (0, dists)


@pytest.mark.parametrize("name", ["wheels", "sdist"])
def test_what_the_commit_holds_in_dist_is_not_handed_on_as_built(name: str, tmp_path: Path) -> None:
    """Both jobs build into dist/ and hand on what lies there. A tracked file would reach the folder that the release
    run is given, and with it the signed list."""
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "custodiet_scientiam-9-py3-none-any.whl").write_bytes(b"tracked")
    build = next(i for i, s in enumerate(steps(name)) if s.get("uses", "").startswith("PyO3/maturin-action@"))
    for s in steps(name)[:build]:
        if "run" in s:
            subprocess.run(["bash", "-e", "-c", s["run"]], cwd=tmp_path, check=True)
    assert [*tmp_path.iterdir()] == []


def test_only_the_program_built_in_this_run_is_attached(tmp_path: Path) -> None:
    """custodes-release.yml, the two steps behind the build: the tag's commit holds an old archive, and a folder with
    the name of the package in which another program lies."""
    target, rust, assets, bin_ = "x86_64-unknown-linux-gnu", tmp_path / "rust", tmp_path / "assets", tmp_path / "bin"
    name = f"custodiet-scientiam-{TAG}-{target}"
    for d in (rust / "target" / target / "release", rust / name, assets, bin_):
        d.mkdir(parents=True)
    for rel, data in ((f"target/{target}/release/custodiet", b"built"), (f"{name}/custodiet", b"tracked"),
                      ("custodiet-scientiam-v0-old.tar.gz", b"tracked"), ("README.md", b""), ("LICENSE.md", b"")):
        (rust / rel).write_bytes(data)
    (tmp_path / "gh.py").write_text(GH, encoding="utf-8")
    (bin_ / "gh").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{tmp_path / "gh.py"}" "$@"\n', encoding="utf-8")
    (bin_ / "gh").chmod(0o755)
    env = {"PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "TAG": TAG, "ASSETS": str(assets)}
    for s in steps("build", PROGRAMS_YML)[-2:]:
        text = s["run"].replace("${{ matrix.target }}", target).replace("${{ matrix.exe }}", "custodiet")
        subprocess.run(["bash", "-e", "-o", "pipefail", "-c", text], cwd=rust, env=env, check=True)
    assert {p.name for p in assets.iterdir()} == {f"{name}.tar.gz", f"{name}.tar.gz.sha256"}
    with tarfile.open(assets / f"{name}.tar.gz") as t:
        t.extractall(tmp_path / "out", filter="data")
    assert (tmp_path / "out" / name / "custodiet").read_bytes() == b"built"


@needs_ssh
def test_tag_must_carry_the_package_version(r: Release) -> None:
    """The last step of the first job, for a release and with no condition that skips it."""
    r.attach()
    last = steps("preflight")[-1]
    assert last["if"] == "github.event_name == 'release'" and "$TAG" in last["run"]
    assert r.run("preflight")[0] == 0
    said = (r.tmp / "job-preflight" / "output").read_text(encoding="utf-8")     # what the later jobs go by
    assert said == f"version={TAG[1:]}\nrelease=true\nbuild=false\n"
    for tag in ("v9.9.9", TAG[1:], TAG[:-1], TAG[:-2], f"{TAG}.1", f"{TAG}rc1", f"x{TAG}", TAG.upper(), ""):
        assert r.run("preflight", tag)[0] == 1, tag
