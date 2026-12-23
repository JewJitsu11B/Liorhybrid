"""DRAFT. The owner sign-off publish mode (owner ruling R032, order of 19 December 2026): python/custodes_cert/releasegate.py
`verify --owner-signoff`, tools/release_attach.py `--owner-signoff` and the pypi.yml jobs that run them.

The mode publishes without a battery decision on the owner's approval of the `pypi` environment, so what it keeps is
the commit and artifact binding (the 0.1.8.2 release went out from a stale commit). A fixture manifest for the tag's
commit passes; each of these is refused: a manifest of another tree, a dist altered after the manifest, a missing
sdist, a version that differs from pyproject.toml, an extra file in the dists folder that the publish workflow would
upload, whatever its ending, a manifest with no signoff field, a dist whose name carries another version or another
package. The signed receipt path is unchanged.

No keys are needed: this mode checks no signature."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import releasegate as rg  # noqa: E402

VERSION = "0.1.9"
WHEEL = f"custodiet_scientiam-{VERSION}-cp313-cp313-manylinux_2_28_x86_64.whl"
SDIST = f"custodiet_scientiam-{VERSION}.tar.gz"
OTHERS = (f"{VERSION}.1", f"{VERSION}rc1", f"{VERSION}0", VERSION[:-2], VERSION[1:], f"1{VERSION}", f"v{VERSION}",
          "1.1.9", "0.2.9", "0.1.8", "019", "0_1_9", "0.1.9 ")


def near(word: str) -> list[object]:
    """Values that are not `word` and that a loose comparison takes for it."""
    half = len(word) // 2
    return [f"{word} ", f" {word}", f"{word}-X", f"X-{word}", word[:-1], word[1:], word[0], word[-1], f"_{word[1:]}",
            f"{word[:half]}_{word[half + 1:]}", f"{word[:-1]}_", word.swapcase(), "", [word], {word: word}]


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True,
                          capture_output=True, text=True).stdout.strip()


class Signed:
    """A checkout at a commit whose pyproject.toml carries VERSION, the built dists and a matching manifest."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / "co"
        self.root.mkdir()
        (self.root / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{VERSION}"\n', encoding="utf-8")
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "c")
        self.commit = git(self.root, "rev-parse", "HEAD")
        self.dists = tmp / "dists"
        self.dists.mkdir()
        (self.dists / WHEEL).write_bytes(b"wheel")
        (self.dists / SDIST).write_bytes(b"sdist")
        self.manifest = tmp / rg.OWNER_SIGNOFF_FILE
        self.write()

    def write(self, **override: object) -> None:
        doc: dict[str, object] = dict(rg.owner_signoff_manifest(VERSION, rg.tree_of(self.root, self.commit), self.dists))
        doc.update(override)
        for k in [k for k, v in override.items() if v is None]:
            del doc[k]
        self.manifest.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")

    def problems(self) -> list[str]:
        return rg.owner_signoff_problems(self.root, self.commit, self.dists, self.manifest)

    def cli(self) -> int:
        return rg.main(["verify", "--owner-signoff", "--manifest", str(self.manifest), "--root", str(self.root),
                        "--commit", self.commit, "--dists", str(self.dists)])


@pytest.fixture
def s(tmp_path: Path) -> Signed:
    return Signed(tmp_path)


def attach_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_attach", REPO / "tools" / "release_attach.py")
    assert spec is not None and spec.loader is not None
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


def test_owner_signoff_manifest_passes_and_says_owner_signed(s: Signed, capsys: pytest.CaptureFixture[str]) -> None:
    assert s.problems() == []
    assert s.cli() == 0
    out = capsys.readouterr().out
    assert "OWNER-SIGNED" in out and "not PASS" in out


def test_manifest_is_integers_and_strings_only(s: Signed) -> None:
    def walk(x: object) -> None:
        if isinstance(x, dict):
            d: dict[Any, Any] = x  # pyright: ignore[reportUnknownVariableType]
            for k, v in d.items():
                assert isinstance(k, str)
                walk(cast(object, v))
        else:
            assert isinstance(x, (str, int)) and not isinstance(x, bool), x
    doc: object = json.loads(s.manifest.read_bytes())
    walk(doc)
    assert json.loads(s.manifest.read_bytes())["schema"] == "custodes.ownersignoff/1"


def test_wrong_tree_is_refused(s: Signed) -> None:
    s.write(commit_tree="0" * 40)
    assert any("is not the tree of the tag's commit" in p for p in s.problems())
    assert s.cli() == 2


def test_later_commit_is_refused(s: Signed) -> None:
    """The stale-commit failure of 0.1.8.2: the manifest was made for one commit, the tag is on another."""
    (s.root / "README").write_text("later\n", encoding="utf-8")
    git(s.root, "add", "-A")
    git(s.root, "commit", "-q", "-m", "later")
    s.commit = git(s.root, "rev-parse", "HEAD")
    assert any("is not the tree of the tag's commit" in p for p in s.problems())


def test_dist_altered_after_the_manifest_is_refused(s: Signed) -> None:
    (s.dists / SDIST).write_bytes(b"rebuilt sdist")
    assert any(f"{SDIST} hashes to" in p for p in s.problems())
    assert s.cli() == 2


def test_missing_sdist_is_refused(s: Signed) -> None:
    (s.dists / SDIST).unlink()
    assert any("recorded in the manifest but not offered" in p for p in s.problems())
    s.write(dists={WHEEL: rg.dist_hashes(s.dists)[WHEEL]})
    assert any("at least one wheel and one sdist" in p for p in s.problems())


def test_version_mismatch_is_refused(s: Signed) -> None:
    s.write(version="0.1.8.2")
    probs = s.problems()
    assert any("is not the pyproject.toml version" in p for p in probs)
    assert any("does not carry the manifest version" in p for p in probs)


def test_dist_named_for_another_version_is_refused(s: Signed) -> None:
    (s.dists / WHEEL).rename(s.dists / WHEEL.replace(VERSION, "0.1.8.2"))
    s.write()
    assert any("does not carry the manifest version" in p for p in s.problems())


def test_dist_of_another_package_in_the_right_version_is_refused(s: Signed) -> None:
    """In the manifest and in the folder, alone and beside the right files."""
    for package in ("other", "Custodiet_scientiam", "xcustodiet_scientiam", "custodiet_scientiam_x", "scientiam"):
        named = [s.dists / n.replace("custodiet_scientiam", package) for n in (WHEEL, SDIST)]
        why = [f"{p.name} does not carry the manifest version {VERSION} of custodiet_scientiam" for p in sorted(named)]
        for p in named:
            p.write_bytes(b"other")
        s.write()
        assert s.problems() == why
        s.write(dists={p.name: hashlib.sha256(b"other").hexdigest() for p in named})
        for n in (WHEEL, SDIST):
            (s.dists / n).unlink()
        assert s.problems() == why
        for n, data in ((WHEEL, b"wheel"), (SDIST, b"sdist")):
            (s.dists / n).write_bytes(data)
        for p in named:
            p.unlink()
    s.write()
    assert s.problems() == []


def test_extra_file_in_dists_is_refused(s: Signed) -> None:
    (s.dists / f"custodiet_scientiam-{VERSION}-cp313-cp313-win_amd64.whl").write_bytes(b"extra")
    assert any("does not record it" in p for p in s.problems())


@pytest.mark.parametrize("name", [f"custodiet_scientiam-{VERSION}{e}" for e in (
    ".zip", ".egg", ".tar.bz2", "", ".tar.gz.asc", ".tar.gz.sig", ".tar.gz.sha256", ".tar.gz.publish.attestation")]
                         + ["custodiet_scientiam-nightly", WHEEL.replace(".whl", ".WHL"), "other-1.0.tar.gz"])
def test_file_that_the_workflow_would_upload_is_refused_whatever_its_ending(
        s: Signed, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    (s.dists / "SHA256SUMS").write_bytes(b"not for upload")      # not fetched by its name: does not matter
    assert s.cli() == 0
    said = capsys.readouterr()
    assert said.err == "" and said.out.endswith(f"every wheel, sdist and custodiet_scientiam-* file in {s.dists}\n")
    (s.dists / name).write_bytes(b"extra")
    probs = s.problems()
    assert f"{name} is offered for upload but the manifest does not record it" in probs
    assert s.cli() == 2
    said = capsys.readouterr()
    assert (said.out, said.err.splitlines()) == ("", [f"REFUSE publish refused: {p}" for p in probs])
    s.write(dists={**rg.dist_hashes(s.dists), name: hashlib.sha256(b"extra").hexdigest()})
    assert s.problems() == [f"{name} does not carry the manifest version {VERSION}"]


def test_one_wrong_field_of_the_manifest_is_refused(s: Signed) -> None:
    """One field is absent or wrong and all else is in order. One other digit in a digest is enough."""
    good: dict[str, Any] = json.loads(s.manifest.read_bytes())
    dists: dict[str, str] = good["dists"]

    def other_digits(digest: str) -> list[str]:
        return [("1" if digest[0] == "0" else "0") + digest[1:], digest[:-1] + ("1" if digest[-1] == "0" else "0")]
    wrong: dict[str, tuple[str, list[object]]] = {      # the field: how the reason begins, and wrong values
        "schema": ("manifest schema is ", ["custodes.ownersignoff/2", 1, *near(rg.OWNER_SIGNOFF_SCHEMA)]),
        "signoff": ("manifest has no signoff field ", [True, *near(rg.OWNER_SIGNOFF_TEXT)]),
        "commit_tree": ("manifest tree ", [s.commit, *other_digits(good["commit_tree"]), *near(good["commit_tree"])]),
        "version": ("manifest has no version", ["", 1, [VERSION]]),
        "dists": ("manifest records no dists ", [{}, [*dists]])}
    for field, (why, values) in wrong.items():
        for value in (None, *values):                   # None: the field is absent
            s.write(**{field: value})
            probs = s.problems()
            assert len(probs) == 1 and probs[0].startswith(why), (field, value, probs)
    for name, digest in dists.items():
        for value in (None, *other_digits(digest), *near(digest)):
            s.write(dists={**dists, name: value})
            probs = s.problems()
            assert len(probs) == 1 and probs[0].startswith(f"{name} hashes to "), (name, value, probs)
    for name in dists:
        s.write(dists={n: h for n, h in dists.items() if n != name})
        assert s.problems() == ["manifest must record at least one wheel and one sdist",
                                f"{name} is offered for upload but the manifest does not record it"]
    s.write()
    assert s.problems() == []


def test_version_is_the_one_of_the_named_commit(s: Signed) -> None:
    """The pyproject.toml of the tag's commit counts, not the one that lies in the checkout."""
    (s.root / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n', encoding="utf-8")
    assert s.problems() == []
    git(s.root, "commit", "-q", "-a", "-m", "another version")
    assert s.problems() == [] and s.cli() == 0
    s.commit = git(s.root, "rev-parse", "HEAD")
    s.write()
    probs = s.problems()
    assert len(probs) == 1 and probs[0].startswith(f"manifest version {VERSION!r} is not the pyproject.toml version ")
    for change in ("no version line", "no file"):
        if change == "no file":
            git(s.root, "rm", "-q", "pyproject.toml")
        else:
            (s.root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        git(s.root, "commit", "-q", "-a", "-m", change)
        s.commit = git(s.root, "rev-parse", "HEAD")
        s.write()
        probs = s.problems()
        assert len(probs) == 1 and probs[0].endswith(" (None)"), (change, probs)


@pytest.mark.parametrize("other", OTHERS)
def test_a_version_that_is_nearly_the_same_is_another_version(s: Signed, other: str) -> None:
    """Of the manifest, of the package at the tag's commit and in each file name, one or two differ."""
    package = f"manifest version {{!r}} is not the pyproject.toml version at {{}} ({VERSION!r})"
    for name in (WHEEL, SDIST):
        renamed = (s.dists / name).rename(s.dists / name.replace(VERSION, other))
        s.write()
        assert s.problems() == [f"{renamed.name} does not carry the manifest version {VERSION}"]
        renamed.rename(s.dists / name)
    for name in (WHEEL, SDIST):
        (s.dists / name).rename(s.dists / name.replace(VERSION, other))
    s.write(version=other)
    assert s.problems() == [package.format(other, s.commit[:12])]
    # neither the version of another table nor a line that only ends like the version line counts
    text = f'[tool.other]\n  version = "{other}"\n[project]\nmin_version = "{other}"\nversion = "{VERSION}"\n'
    (s.root / "pyproject.toml").write_text(text, encoding="utf-8")
    git(s.root, "commit", "-q", "-a", "-m", "one more line")
    s.commit = git(s.root, "rev-parse", "HEAD")
    s.write(version=other)
    assert s.problems() == [package.format(other, s.commit[:12])]


def test_every_sign_of_a_long_version_counts(s: Signed) -> None:
    version = "0.1.9.dev20261223"
    (s.root / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    git(s.root, "commit", "-q", "-a", "-m", "a long version")
    s.commit = git(s.root, "rev-parse", "HEAD")
    named = [(s.dists / n).rename(s.dists / n.replace(VERSION, version)) for n in (WHEEL, SDIST)]
    s.write(version=version)
    assert s.problems() == []
    for other in (version.upper(), *(f"{version[:i]}_{version[i + 1:]}" for i in range(len(version)))):
        s.write(version=other)
        package = f"manifest version {other!r} is not the pyproject.toml version at {s.commit[:12]} ({version!r})"
        assert s.problems() == [package, *(f"{p.name} does not carry the manifest version {other}" for p in named)]


def test_no_file_is_passed_over_because_of_its_name(s: Signed) -> None:
    """All odd names at once, each with its reasons: in the folder only, in both with other bytes, in the list only."""
    names = sorted(["other-9-py3-none-any.whl", "other-9.tar.gz"] + [f"custodiet_scientiam-{n}" for n in (
        "", ".", "~", " ", "a b", "\u00e9.zip", "9.9.9+local.exe", "x" * 200, "9.TAR.GZ", ".whl", "SHA256SUMS", "9.tmp",
        "9.bak", "9.egg", "9.tar.gz", "9.tar.gz.asc", "9.tar.gz.publish.attestation", "9.whl.metadata",
        "9-py3-none-win32.whl", "9-py3-none-linux_aarch64.whl")])
    version = [f"{n} does not carry the manifest version {VERSION}" for n in names]
    recorded = rg.dist_hashes(s.dists)
    for n in names:
        (s.dists / n).write_bytes(b"x")
    offered = [f"{n} is offered for upload but the manifest does not record it" for n in names]
    assert s.problems() == [*offered, *version]
    s.write(dists={**recorded, **dict.fromkeys(names, "0" * 64)})
    found = hashlib.sha256(b"x").hexdigest()[:12]
    assert s.problems() == [*(f"{n} hashes to {found}, the manifest recorded 000000000000" for n in names), *version]
    for n in names:
        (s.dists / n).unlink()
    assert s.problems() == [*(f"{n} is recorded in the manifest but not offered for upload" for n in names), *version]


def test_each_of_the_four_files_of_a_release_is_compared(s: Signed) -> None:
    """Each has other bytes, then is missing, then lies there under a name that is nearly its own."""
    for tags in ("cp313-cp313-manylinux_2_28_aarch64", "cp313-cp313-win_amd64"):
        (s.dists / f"custodiet_scientiam-{VERSION}-{tags}.whl").write_bytes(tags.encode())
    s.write()
    assert s.problems() == [] and len(rg.dist_files(s.dists)) == 4
    for p in rg.dist_files(s.dists):
        data = p.read_bytes()
        p.write_bytes(data + b" ")
        assert [x.split(" to ")[0] for x in s.problems()] == [f"{p.name} hashes"]
        p.unlink()
        assert s.problems() == [f"{p.name} is recorded in the manifest but not offered for upload"]
        p.write_bytes(data)
        other = p.rename(p.with_name(p.name.replace("scientiam-", "scientiam_X-")))
        assert s.problems() == [f"{other.name} is offered for upload but the manifest does not record it",
                                f"{p.name} is recorded in the manifest but not offered for upload",
                                f"{other.name} does not carry the manifest version {VERSION} of custodiet_scientiam"]
        other.rename(p)
    s.dists.rename(s.dists.with_name("gone"))
    probs = s.problems()
    assert len(probs) == 4 and all(x.endswith("is recorded in the manifest but not offered for upload") for x in probs)


def test_unknown_commit_and_missing_folder_are_refused_with_a_reason(s: Signed) -> None:
    known, s.commit = s.commit, "0" * 40
    probs = s.problems()
    assert len(probs) == 1 and "is not in this checkout" in probs[0], probs
    s.commit = known
    s.dists.rename(s.dists.with_name("gone"))
    assert s.problems() == [f"{n} is recorded in the manifest but not offered for upload" for n in (WHEEL, SDIST)]


def test_version_that_a_file_name_carries() -> None:
    for name, version in ((WHEEL, VERSION), (SDIST, VERSION), ("a-12.whl", "12"), ("a-1-2.tar.gz", "1-2"),
                          ("a.whl", None), ("a.tar.gz", None), ("a-12.tar.xz", None), ("a-12.zip", None)):
        assert rg.dist_version(name) == version, name


def test_manifest_without_signoff_is_refused(s: Signed) -> None:
    s.write(signoff=None)
    assert any("no signoff field" in p for p in s.problems())
    s.write(signoff="signed by someone")
    assert any("no signoff field" in p for p in s.problems())


def test_no_manifest_or_bad_manifest_is_refused(s: Signed) -> None:
    s.manifest.write_text("[1]", encoding="utf-8")
    assert any("not a JSON object" in p for p in s.problems())
    s.manifest.write_text("{", encoding="utf-8")
    assert any("unreadable" in p for p in s.problems())
    s.manifest.unlink()
    assert any("no owner-signoff.json" in p for p in s.problems())


def test_sabotage_without_the_tree_check_a_wrong_tree_passes(s: Signed, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: the commit binding removed, a manifest for another tree would pass; the binding is load-bearing."""
    s.write(commit_tree="0" * 40)
    assert s.problems()

    def fake_tree(root: Path, rev: str) -> str:
        return "0" * 40

    monkeypatch.setattr(rg, "tree_of", fake_tree)
    assert s.problems() == []


def test_old_receipt_path_is_unchanged(tmp_path: Path) -> None:
    """The receipt verify still refuses a missing receipt and still demands --receipt and --report."""
    s = Signed(tmp_path)
    assert any("no receipt.json" in p for p in rg.problems(tmp_path / "receipt.json", tmp_path / "report.json",
                                                            s.root, s.commit, s.dists))
    with pytest.raises(SystemExit):
        rg.main(["verify", "--root", str(s.root), "--commit", s.commit, "--dists", str(s.dists)])
    with pytest.raises(SystemExit):
        rg.main(["verify", "--owner-signoff", "--root", str(s.root), "--commit", s.commit, "--dists", str(s.dists)])


def test_release_attach_owner_signoff_dry_run(s: Signed, capsys: pytest.CaptureFixture[str]) -> None:
    """release_attach.py --owner-signoff: builds the manifest from the dists and the HEAD tree, checks it, attaches
    owner-signoff.json and the dists and no receipt files. Dry run: nothing is created."""
    ra = attach_module()
    out = s.manifest.parent / "built" / "owner-signoff.json"
    out.parent.mkdir()
    (s.dists / "SHA256SUMS").write_bytes(b"not for upload")
    probs, cmd = ra.plan_owner_signoff(s.root, s.dists, ra.MIRROR, s.commit, out)
    assert probs == [], probs
    assert cmd[:4] == ["gh", "release", "create", f"v{VERSION}"] and cmd[cmd.index("--target") + 1] == s.commit
    assert {*cmd[cmd.index("--notes") + 2:]} == {str(out), str(s.dists / WHEEL), str(s.dists / SDIST)}
    assert any("OWNER-SIGNED" in c for c in cmd)
    s.manifest = out
    assert s.problems() == []
    for target in ("abc", "", s.commit[:-1], s.commit + "0", "g" * 40):
        probs, _ = ra.plan_owner_signoff(s.root, s.dists, ra.MIRROR, target, out)
        assert probs == [f"--target {target!r} is not a full commit id of the mirror"]
    # the CLI path, dry run
    setattr(ra, "ROOT", s.root)
    assert ra.main(["--owner-signoff", "--dists", str(s.dists), "--target", s.commit, "--manifest-out", str(out),
                    "--dry-run"]) == 0
    assert "gh release create" in capsys.readouterr().out
    with pytest.raises(SystemExit):      # neither --owner-signoff nor --report-dir
        ra.main(["--dists", str(s.dists), "--target", s.commit])


def test_release_attach_owner_signoff_needs_a_version_and_a_commit(s: Signed, tmp_path: Path) -> None:
    ra, out = attach_module(), s.manifest.parent / "m.json"
    (s.root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no version in pyproject.toml"):
        ra.plan_owner_signoff(s.root, s.dists, ra.MIRROR, s.commit, out)
    (tmp_path / "no-checkout").mkdir()
    probs, cmd = ra.plan_owner_signoff(tmp_path / "no-checkout", s.dists, ra.MIRROR, s.commit, out)
    assert len(probs) == 1 and probs[0].startswith("no release commit: ") and cmd == [] and not out.exists()


def test_release_attach_owner_signoff_refuses_a_missing_sdist(s: Signed) -> None:
    ra = attach_module()
    (s.dists / SDIST).unlink()
    probs, _ = ra.plan_owner_signoff(s.root, s.dists, ra.MIRROR, s.commit, s.manifest.parent / "m.json")
    assert any("at least one wheel and one sdist" in p for p in probs)


def test_workflow_has_both_modes_and_the_environment() -> None:
    wf = (REPO / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
    pub = wf[wf.index("\n  publish:"):]
    pub = pub[:pub.index("\n  # ", 1)] if "\n  # " in pub[1:] else pub
    dec = wf[wf.index("\n  release-decision:"):wf.index("\n  publish:")]
    assert "environment: pypi" in pub
    for job in (dec, pub):
        assert "releasegate verify --owner-signoff" in job and "owner-signoff.json" in job
        assert "releasegate verify --root" in job and "--receipt" in job      # the receipt path, unchanged
    assert "R032" in wf and "OWNER-SIGNED" in wf and "0.1.8.2" in wf
