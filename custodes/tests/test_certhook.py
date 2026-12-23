"""The hooks that name what is not stored (custodes_cert.certhook, R040), run as Claude Code runs them: a process of
its own with the hook's JSON on stdin, on a real checkout with real .olean files. No Lean runs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from custodes_cert import certhook as ch  # noqa: E402

BUILD = "cd lean && lake build Paper"


@pytest.fixture()
def box(tmp_path: Path) -> SimpleNamespace:
    top = tmp_path / "a repo"
    proj = top / "paper"
    lib = proj / ".lake" / "build" / "lib" / "lean"
    lib.mkdir(parents=True)
    (proj / "lakefile.toml").write_text('name = "Paper"\n')
    (proj / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n")
    (proj / "lake-manifest.json").write_text('{"packages": []}')
    (top / ".gitignore").write_text(".lake/\n.work/\n")
    (top / ".claude").mkdir()
    subprocess.run(["git", "init", "-q", str(top)], check=True)
    log = tmp_path / "lean-started"
    fake = tmp_path / "bin"
    fake.mkdir()
    for n in ("lake", "lean", "elan"):
        (fake / n).write_text(f"#!/bin/sh\necho {n} >> '{log}'\n")
        (fake / n).chmod(0o755)

    def build(name: str, content: str = "x") -> None:
        (lib / f"{name}.olean").write_text(content)

    def hook(mode: str, command: str = "", event: str = "PostToolUse", session: str = "s1", **k: Any) -> dict[str, Any]:
        data = {"session_id": session, "cwd": str(top), "hook_event_name": event, "tool_name": "Bash",
                "tool_input": {"command": command}, **k}
        env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", "CUSTODES_ALEXANDRIA": str(tmp_path / "store"),
               "PYTHONPATH": os.pathsep.join([str(REPO / "python"), os.environ.get("PYTHONPATH", "")])}
        env.pop("CLAUDE_CODE_REMOTE", None)
        r = subprocess.run([sys.executable, "-m", "custodes_cert.certhook", mode, "--root", str(top)], input=json.dumps(data),
                           capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)
        assert r.returncode == 0 and not log.exists(), r.stderr
        out: dict[str, Any] = json.loads(r.stdout) if r.stdout.strip() else {}
        return out
    return SimpleNamespace(top=top, build=build, hook=hook, store=tmp_path / "store", tmp=tmp_path)


def said(out: dict[str, Any]) -> str:
    return str(out.get("hookSpecificOutput", {}).get("additionalContext", ""))


@pytest.mark.parametrize("event", ["PostToolUse", "PostToolUseFailure"])
def test_a_build_names_what_is_not_stored_and_how_to_store_it(box: SimpleNamespace, event: str) -> None:
    box.hook("start")
    box.build("Paper")
    out = box.hook("post", BUILD, event)
    assert out["hookSpecificOutput"]["hookEventName"] == event
    assert "module Paper" in said(out) and "certstore module Paper --project" in said(out) and "unsigned" in said(out)


def test_quoted_text_is_not_a_command(box: SimpleNamespace) -> None:
    box.hook("start")
    box.build("Paper")
    for c in ('echo "lake build Paper"', "git commit -m 'lake build works'", "grep -n 'lake' notes.md",
              "cat > n.md <<'E'\nlake build Paper\nE\n", "ls paper"):
        assert box.hook("post", c) == {}, c


def test_nothing_missing_nothing_said(box: SimpleNamespace) -> None:
    box.hook("start")
    assert box.hook("post", BUILD) == {} and box.hook("stop") == {}


def test_stop_blocks_once_per_item(box: SimpleNamespace) -> None:
    box.hook("start")
    box.build("Paper")
    first = box.hook("stop")
    assert first["decision"] == "block" and "module Paper" in first["reason"]
    assert box.hook("stop") == {} and box.hook("stop", stop_hook_active=True) == {}
    box.build("Second")
    later = box.hook("stop", stop_hook_active=True)         # a hook has continued this turn: the user is told, no more
    assert "decision" not in later and "module Second" in later["systemMessage"] and "module Paper" not in later["systemMessage"]
    second = box.hook("stop")                               # the end of the next turn
    assert second["decision"] == "block" and "Second" in second["reason"] and "module Paper" not in second["reason"]
    box.build("Paper", "other content")
    assert "module Paper" in box.hook("stop")["reason"]     # made again with other content


@pytest.mark.parametrize("same", [False, True])
def test_a_build_that_goes_on_holds_a_turn_once(box: SimpleNamespace, same: bool) -> None:
    """Another session, or a build in the background, makes something new before every Stop (B2 of the check of 27f55e2)."""
    box.hook("start")
    held: list[object] = []
    for n in range(6):
        box.build("Other" if same else f"Other{n}", str(n))
        held.append(box.hook("stop", stop_hook_active=n > 0).get("decision"))
    assert held == ["block"] + [None] * 5
    last = box.hook("stop")                                 # nothing is forgotten: the next turn asks for the rest
    assert "Other" in last["reason"] and last["reason"].count("NOT STORED") == (1 if same else 5)
    assert "new since this session began" in last["reason"] and "asked once per item" in last["reason"]
    assert box.hook("stop") == {}


def test_a_second_start_keeps_the_first_baseline(box: SimpleNamespace) -> None:
    """SessionStart comes again after a resume and a compaction; what was made before it is still new."""
    box.hook("start")
    box.build("Paper")
    box.hook("start")
    assert "module Paper" in box.hook("stop")["reason"]


def test_a_start_in_the_middle_of_a_session_does_not_forgive_what_it_made(box: SimpleNamespace) -> None:
    """The first start found no notes, or not this checkout; the one after a compaction finds what the session has made."""
    box.build("Old")
    os.utime(box.top / "paper/.lake/build/lib/lean/Old.olean", (1e9, 1e9))
    box.build("New")
    t = box.tmp / "t.jsonl"
    t.write_text('{"timestamp":"2020-01-01T00:00:00.000Z"}\n')
    box.hook("start", transcript_path=str(t))
    out = box.hook("stop", transcript_path=str(t))
    assert "New" in out["reason"] and "Old" not in out["reason"]


@pytest.mark.parametrize("notes", [
    "[]", "x", '{"baseline": ["x"], "blocked": {}, "told": 1}', '{"baseline": {"%s": 5}, "blocked": null}',
    '{"baseline": {"%s": [["x"]]}, "blocked": [["x"], 3], "told": [{}]}'])
def test_notes_of_another_shape_do_not_stop_the_hook(box: SimpleNamespace, notes: str) -> None:
    box.build("Paper")
    f = ch.state_file("s1", box.store / "sessions")
    f.parent.mkdir(parents=True)
    f.write_text(notes.replace("%s", str(box.top)))
    t = box.tmp / "t.jsonl"
    t.write_text('{"timestamp":"2020-01-01T00:00:00Z"}\n')
    assert "module Paper" in box.hook("stop", transcript_path=str(t))["reason"]
    assert box.hook("stop", transcript_path=str(t)) == {} and "module Paper" in said(box.hook("post", BUILD))


def test_a_check_with_no_recorded_end_never_blocks(box: SimpleNamespace) -> None:
    """A source of a check without a verdict is `unknown`: refused, stopped or still running."""
    box.hook("start")
    work = box.top / ".work" / "certs"
    work.mkdir(parents=True)
    (work / "0123.lean").write_text("theorem t : True := trivial\n")
    assert "UNKNOWN: 1" in said(box.hook("post", BUILD)) and box.hook("stop") == {}


def test_what_is_older_than_the_session_is_named_once_and_never_blocks(box: SimpleNamespace) -> None:
    box.build("Old")
    box.hook("start")
    assert box.hook("stop") == {}
    assert "older than this session" in said(box.hook("post", BUILD)) and box.hook("post", BUILD) == {}


def test_without_a_start_the_transcript_dates_the_session(box: SimpleNamespace) -> None:
    box.build("Old")
    os.utime(box.top / "paper/.lake/build/lib/lean/Old.olean", (1e9, 1e9))
    box.build("New")
    t = box.tmp / "t.jsonl"
    t.write_text('{"type":"x"}\n{"timestamp":"2020-01-01T00:00:00.000Z"}\n')
    out = box.hook("stop", transcript_path=str(t))
    assert "New" in out["reason"] and "Old" not in out["reason"]
    assert box.hook("stop", session="s2") == {}             # no date at all: nothing is claimed about the session


def test_a_hook_that_cannot_decide_says_so_and_lets_go(box: SimpleNamespace) -> None:
    box.build("Paper")
    (box.top / ".git" / "HEAD").unlink()
    (box.top / "paper" / "lakefile.toml").unlink()
    box.store.write_text("a file where the store should be")
    out = box.hook("stop")
    assert "could not decide" in out["systemMessage"] and "decision" not in out


def test_notes_that_cannot_be_written_do_not_block_forever(box: SimpleNamespace) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    t = box.tmp / "t.jsonl"
    t.write_text('{"timestamp":"2020-01-01T00:00:00Z"}\n')
    box.build("Paper")
    box.store.mkdir()
    box.store.chmod(0o555)
    try:
        assert "module Paper" in said(box.hook("post", BUILD, transcript_path=str(t)))
        for _turn in range(2):
            held = box.hook("stop", transcript_path=str(t))
            assert held["decision"] == "block" and "at the end of each turn, because the notes" in held["reason"]
            assert "decision" not in box.hook("stop", transcript_path=str(t), stop_hook_active=True)
    finally:
        box.store.chmod(0o755)


@pytest.mark.parametrize("command", [
    "lake build", "PATH=$HOME/.elan/bin:$PATH lake env lean X.lean", "~/.elan/bin/lake build", '"$HOME/.elan/bin/lake" build',
    "timeout 60 lake build A", "tools/timed.sh x --budget 4 -- lake build A", "bash -lc 'cd x && lake build'",
    'wsl.exe -d Ubuntu -- bash -lc "cd ~/x && lake build A"', "wsl.exe -d Ubuntu -- lake build", "a; b && (lake build)",
    "python3 -m custodes_cert.run c.json", "PYTHONPATH=p nice python -m custodes_cert.api check c.json",
    "custodiet workspace check", "for m in A B; do lake build $m; done", "bash <<'E'\nlake build\nE", "if ! lake build; then x; fi",
    "x=$(lake build 2>&1)", "bash 'my build.sh'", "bash b.sh", "./b.sh", "python c.py",
    'echo "$(lake build)"', 'echo "a `lake build` b"', 'echo "$(cd $(pwd) && lake build)"', "source b.sh", ". b.sh",
    "find . -name x -exec lake build \\;", "parallel lake build ::: A B", "parallel 'lake build {}' ::: A B",
    "echo 'lake build' | bash", "printf 'lake build\\n' | /bin/sh -s", "cat b.sh | bash", "su - u -c 'lake build'",
    "tmux new -d 'lake build A'", "tmux new -d lake build A", "python3 -c \"import subprocess; subprocess.run(['lake', 'build'])\""])
def test_commands_worth_a_look(command: str, tmp_path: Path) -> None:
    (tmp_path / "b.sh").write_text("set -e\nlake build Paper\n")
    (tmp_path / "my build.sh").write_text("lake build Paper\n")
    (tmp_path / "c.py").write_text("subprocess.run(['lake', 'build'])\n")
    assert ch.makes(command, tmp_path)


@pytest.mark.parametrize("command", [
    'echo "lake build"', "echo lake build", "git commit -m 'run lake build'", 'git commit -m "x; lake build"',
    "grep lake b.sh", "cat b.sh", "ls .lake/build", "cat <<E > f\nlake build\nE\nls", "# lake build", "rg 'python -m custodes_cert.run' .",
    "vim lake.md", "", "cd lake", "python -c 'print(1)'", "bash other.sh", "bash -c 'echo hello world'",
    'echo "$(date) lake build"', "echo 'lake build' | grep lake", "echo 'lake build' | tee x.sh", "find . -name lake", "source other.sh",
    "echo '$(lake build)'", 'echo "\\$(lake build)"', "python -c 'print(\"lake build\")'", "echo 'lake build' > x; ls | bash_it"])
def test_commands_not_worth_a_look(command: str, tmp_path: Path) -> None:
    (tmp_path / "b.sh").write_text("lake build Paper\n")
    (tmp_path / "other.sh").write_text("echo hi > .lake/x; snowflake lake-house\n")
    assert not ch.makes(command, tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="the paths as Linux spells them")
def test_windows_and_wsl_spellings_name_the_same_file() -> None:
    want = Path("/mnt/t/tmp/a b.sh")
    for s in ("T:/tmp/a b.sh", "T:\\tmp\\a b.sh", "/mnt/t/tmp/a b.sh", "t:/tmp/a b.sh"):
        assert ch.local_path(s) == want
    for s in ("\\\\wsl.localhost\\Ubuntu\\home\\u\\x", "//wsl$/Ubuntu/home/u/x", "//wsl.localhost/ubuntu/home/u/x", "/home/u/x"):
        assert ch.local_path(s) == Path("/home/u/x")


def test_the_checkout_wires_the_hooks_and_keeps_the_old_ones() -> None:
    f = REPO.parent / ".claude" / "settings.json"
    if not f.is_file():
        pytest.skip("not a checkout: the package tree alone has no .claude")
    hooks = json.loads(f.read_text(encoding="utf-8"))["hooks"]

    def commands(event: str) -> list[tuple[str, str]]:
        return [(str(g.get("matcher", "")), str(h["command"])) for g in hooks[event] for h in g["hooks"]]
    for event, mode in (("PostToolUse", "post"), ("PostToolUseFailure", "post")):
        assert any(m == "Bash|PowerShell" and c.endswith(f"custodes_cert.certhook {mode}") for m, c in commands(event))
    for event, mode in (("SessionStart", "start"), ("Stop", "stop")):
        assert any(c.endswith(f"custodes_cert.certhook {mode}") for _, c in commands(event))
    battery = 'bash "$CLAUDE_PROJECT_DIR/docs/paper_standard/battery_hook.sh"'
    assert ("Write|Edit", f"{battery} edit") in commands("PostToolUse")
    assert ("Bash", f"{battery} commit") in commands("PreToolUse")


def test_the_wired_command_runs(box: SimpleNamespace) -> None:
    f = REPO.parent / ".claude" / "settings.json"
    if not f.is_file():
        pytest.skip("not a checkout: the package tree alone has no .claude")
    cmd = json.loads(f.read_text(encoding="utf-8"))["hooks"]["Stop"][0]["hooks"][0]["command"]
    r = subprocess.run(["sh", "-c", cmd], input="{}", capture_output=True, text=True, timeout=60, cwd=box.tmp, env={
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(box.tmp), "CLAUDE_PROJECT_DIR": str(REPO.parent)})
    assert r.returncode == 0 and r.stderr == "" and "could not decide" not in r.stdout
