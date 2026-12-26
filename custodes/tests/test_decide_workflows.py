"""The workflow steps that compare the shipped decision program (v0.1.9.1, S5), run as they are written in the files.

Each platform's program is compared with the committed table before it is uploaded; the planted answers have to be found;
a release build has to refuse them, for that reason; and the Python job may not skip the tests of the real program. The
steps run here in a folder like the runner's, with the program of this checkout as the good case and with stand-ins that
put it before a changed line, an older table or no program at all. Windows and macOS run only on their own runners."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner, stepdecide as sd  # noqa: E402
from tests import test_stepdecide as ts  # noqa: E402
from tests.test_publish_workflow import job, steps as with_comments  # noqa: E402

OWN = REPO / ".github" / "workflows"
TOP = REPO.parent / ".github" / "workflows"          # absent in the mirror
COMPARE = "tools/decide_match.py"
TARGET = "x86_64-unknown-linux-gnu"
posix = pytest.mark.skipif(os.name == "nt", reason="the stand-ins are scripts with a #! line")


def text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def both(name: str) -> list[Path]:
    return [p for p in (OWN / name, TOP / name) if p.is_file()]


def steps(name: str, yml: str) -> list[dict[str, str]]:
    """The steps without comment lines: one that stands before a step would count as a part of the step above it."""
    return [{k: re.sub(r"^ *#.*\n?", "", v, flags=re.M).strip() for k, v in s.items()} for s in with_comments(name, yml)]


def at(found: list[dict[str, str]], part: str) -> int:
    hits = [i for i, s in enumerate(found) if part in s.get("run", "") + s.get("uses", "")]
    assert len(hits) == 1, (part, hits)
    return hits[0]


def shell(run: str, cwd: Path, **env: str) -> tuple[int, str]:
    """One step, as GitHub starts `shell: bash`."""
    r = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", run], cwd=cwd, env={**os.environ, **env},
                       capture_output=True, text=True, timeout=300, check=False, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr


def script(place: Path, body: str) -> Path:
    place.parent.mkdir(parents=True, exist_ok=True)
    place.unlink(missing_ok=True)
    place.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    place.chmod(0o755)
    return place


@pytest.fixture(scope="module")
def real() -> Path:
    exe = sd.own_program()
    assert exe is not None and exe.is_file(), "tests/conftest.py builds the program of this checkout"
    return exe


def faults(real: Path) -> dict[str, str | None]:
    """What a stand-in does in place of the program; None: there is none."""
    return {"a changed line": f"""'{real}' "$@" | sed '0,/^reuse 1 0 -> REUSED$\\|^reuse 1 1 -> REUSED$/s/-> REUSED/-> ERROR/'""",
            "another version": f"""'{real}' "$@" | sed 's/"table":"[0-9a-f]*"/"table":"{"0" * 64}"/'""",
            "no such command": "echo 'unknown command: decide' >&2; exit 2",
            "missing": None}


# ------------------------------------------------------------------------------------------------- what is compared

def test_every_program_is_compared_before_it_is_handed_on() -> None:
    wheels = steps("wheels", text(OWN / "pypi.yml"))
    build, compare, upload = (at(wheels, x) for x in ("PyO3/maturin-action@", COMPARE, "actions/upload-artifact@"))
    assert build < compare < upload and at(wheels, "pip install") < compare
    assert not any("if" in s or "continue-on-error" in s for s in wheels)       # no platform is left out
    rows = re.findall(r"- \{ os: ([\w.-]+), +target: ([\w-]+), ", job("wheels", text(OWN / "pypi.yml")))
    assert rows == [("ubuntu-24.04", "x86_64"), ("ubuntu-24.04-arm", "aarch64"), ("windows-2025", "x86_64-pc-windows-msvc")]
    for p in both("custodes-release.yml"):
        found = steps("build", text(p))
        build, compare, pack, upload = (at(found, x) for x in ("cargo build", COMPARE, "tar czf", "gh release upload"))
        assert build < compare < pack < upload, p
        assert not any("if" in s or "continue-on-error" in s for s in found), p
        exe = "target/${{ matrix.target }}/release/${{ matrix.exe }}"
        assert exe in found[compare]["run"] and f"cp {exe} " in found[pack]["run"], p


def stops_the_release(yml: str) -> bool:
    """A wheel job that fails leaves the run without an sdist: the sdist job waits for all of them, has no condition that
    lets it run after a failure (always(), failure(), ! cancelled()), and no failure is passed over."""
    wheels, sdist = ([ln.strip() for ln in re.sub(r"(^|\s)#.*", "", job(n, yml).split("    steps:\n")[0], flags=re.M).splitlines()
                      if ln.strip()] for n in ("wheels", "sdist"))
    return (sdist == ["needs: [preflight, wheels]", "if: needs.preflight.outputs.build == 'true'", "runs-on: ubuntu-24.04"]
            and not any("continue-on-error" in ln for ln in wheels) and yml.count("dist/*.tar.gz") == 1)


def test_a_difference_on_one_platform_leaves_no_sdist() -> None:
    """The gate refuses a release without an sdist (test_owner_signoff.py, test_release_publish_gate.py)."""
    yml = text(OWN / "pypi.yml")
    assert stops_the_release(yml)
    needs, build = "    needs: [preflight, wheels]\n", "    if: needs.preflight.outputs.build == 'true'\n    runs-on: ubuntu-24.04\n"
    for old, new in ((needs, "    needs: preflight\n"), (needs, "    needs: preflight   # [preflight, wheels]\n"),
                     (build, build.replace("if: ", "if: always() && ")), (build, build.replace("if: ", "if: ${{ !cancelled() }} && ")),
                     ("      fail-fast: false\n", "      fail-fast: false\n    continue-on-error: true\n"),
                     ("          path: dist/*.whl\n", "          path: |\n            dist/*.whl\n            dist/*.tar.gz\n")):
        assert yml.count(old) == 1, old
        assert not stops_the_release(yml.replace(old, new)), new


def test_a_platform_that_is_not_compared_is_named() -> None:
    words = "step decisions not compared on this platform"
    assert text(REPO / "tools" / "release_attach.py").count(words) == 1
    assert text(REPO / "tools" / "release_attach.py").count("{NOT_COMPARED}") == 2
    assert words in text(OWN / "custodes-release.yml") and "macos" not in text(OWN / "custodes-release.yml")
    assert "not compared on this platform" in " ".join(text(REPO / "README.md").split())


def test_the_release_run_compares_with_lean() -> None:
    step = next(s for s in runner.load_registry(REPO).steps if s.id == "decidematch")
    assert step.kind == "decide" and set(step.builds) == {"lean", "cli"}
    assert list(step.command) == ["{python}", COMPARE]       # neither --without-lean nor another program


# --------------------------------------------------------------------------------------------- the steps, as written

@posix
@pytest.mark.parametrize("name", ["custodiet", "custodes"])
def test_wheel_step(name: str, real: Path, tmp_path: Path) -> None:
    found = steps("wheels", text(OWN / "pypi.yml"))
    run = found[at(found, COMPARE)]["run"]
    bin_, dist = tmp_path / "t" / "v" / "bin", tmp_path / "co" / "dist"
    dist.mkdir(parents=True)
    for folder in ("tools", "python", "lean"):
        (tmp_path / "co" / folder).symlink_to(REPO / folder)
    (dist / "a.whl").touch()
    script(bin_ / "python", f"exec '{sys.executable}' \"$@\"")
    for x in ("custodiet", "custodes"):
        shutil.copy(real, bin_ / x)

    def go() -> tuple[int, str]:
        return shell(run, tmp_path / "co", RUNNER_TEMP=str(tmp_path / "t"))
    code, said = go()
    assert code == 0 and said.count("Matched with the committed table") == 2, said
    planted = faults(real)
    for what in planted if name == "custodiet" else ("a changed line", "missing"):      # the second program: it is asked too
        body = planted[what]
        (bin_ / name).unlink()
        if body is not None:
            script(bin_ / name, body)
        code, said = go()
        assert code != 0, (what, said)
        (bin_ / name).unlink(missing_ok=True)
        shutil.copy(real, bin_ / name)
    (dist / "b.whl").touch()
    assert go() == (1, "not one wheel in dist/: dist/a.whl dist/b.whl\n")


@posix
@pytest.mark.parametrize("where", ["own", "top"])
def test_binary_step(where: str, real: Path, tmp_path: Path) -> None:
    yml = (OWN if where == "own" else TOP) / "custodes-release.yml"
    if not yml.is_file():
        pytest.skip("not inside Liorhybrid (the mirror has no parent workflow)")
    found = steps("build", text(yml))
    run = found[at(found, COMPARE)]["run"].replace("${{ matrix.target }}", TARGET).replace("${{ matrix.exe }}", "custodiet")
    assert "${{" not in run
    exe = tmp_path / "rust" / "target" / TARGET / "release" / "custodiet"
    exe.parent.mkdir(parents=True)
    for folder in ("tools", "python", "lean"):
        (tmp_path / folder).symlink_to(REPO / folder)
    script(tmp_path / "bin" / "python", f"exec '{sys.executable}' \"$@\"")
    path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"
    shutil.copy(real, exe)
    assert shell(run, tmp_path / "rust", PATH=path)[0] == 0
    for what, body in faults(real).items():
        exe.unlink()
        if body is not None:
            script(exe, body)
        code, said = shell(run, tmp_path / "rust", PATH=path)
        assert code != 0, (what, said)
        exe.unlink(missing_ok=True)
        shutil.copy(real, exe)


def test_both_rust_workflows_hold_the_same_planted_steps() -> None:
    found = [[(s["name"], s["run"]) for s in steps("build", text(p)) if "planted" in s.get("run", "")] for p in both("rust.yml")]
    assert all(len(f) == 3 and f == found[0] for f in found)


REFUSED = "error: planted-answers changes decisions on purpose: it is for tests and never for a release build"


@posix
@pytest.mark.parametrize("said, code, want", [
    (REFUSED, 101, 0), ("    Finished `release` profile", 0, 1), (REFUSED, 0, 1),
    ("error: no matching package named `sha2` found", 101, 1), ("", 101, 1),
    (f"error[E0425]: cannot find value `x`\n13 | compile_error!(\"{REFUSED[7:]}\");", 101, 1)])
def test_the_refusal_counts_only_for_its_own_reason(said: str, code: int, want: int, tmp_path: Path) -> None:
    script(tmp_path / "bin" / "cargo", f"cat >&2 <<'END'\n{said}\nEND\nexit {code}")
    found = steps("build", text(OWN / "rust.yml"))
    run = found[at(found, "cargo check")]["run"]
    assert shell(run, tmp_path, PATH=f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")[0] == want


@posix
def test_the_planted_step_refuses_a_program_without_planted_answers(real: Path, tmp_path: Path) -> None:
    found = steps("build", text(OWN / "rust.yml"))
    run = found[at(found, COMPARE)]["run"]
    exe = tmp_path / "rust" / "target" / "planted" / "debug" / "custodiet"
    exe.parent.mkdir(parents=True)
    for folder in ("tools", "python", "lean"):
        (tmp_path / folder).symlink_to(REPO / folder)
    assert shell(run, tmp_path / "rust")[0] == 2                 # nothing was built
    shutil.copy(real, exe)
    code, said = shell(run, tmp_path / "rust")
    assert code == 1 and "seen in: none" in said, said


# ------------------------------------------------------------------------------------------------- the Python job

def test_the_python_job_fetches_the_crates_and_may_not_skip() -> None:
    yml = TOP / "custodes-ci.yml"
    if not yml.is_file():
        pytest.skip("not inside Liorhybrid (the mirror has no parent workflow)")
    found = steps("pytest", text(yml))
    assert at(found, "cargo fetch --locked") < at(found, "tools/ci_pytest.sh")
    assert found[at(found, "cargo fetch --locked")]["working-directory"] == "custodes/rust"
    assert '      CUSTODES_CARGO_REQUIRED: "1"' in job("pytest", text(yml)).split("    steps:\n")[0]


@posix
@pytest.mark.parametrize("missing", ["cargo", "a crate"])
def test_a_program_that_cannot_be_built_is_a_failure_in_that_job(missing: str, monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path) -> None:
    if missing == "a crate":
        script(tmp_path / "cargo", "echo 'perhaps a crate was not downloaded, and --offline was given' >&2; exit 101")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}/nowhere")
    monkeypatch.delenv("CUSTODES_CARGO_REQUIRED", raising=False)
    with pytest.raises(pytest.skip.Exception):
        ts.cargo(["build"], tmp_path / "target")
    monkeypatch.setenv("CUSTODES_CARGO_REQUIRED", "1")
    with pytest.raises(pytest.fail.Exception, match="CUSTODES_CARGO_REQUIRED is set"):
        ts.cargo(["build"], tmp_path / "target")
