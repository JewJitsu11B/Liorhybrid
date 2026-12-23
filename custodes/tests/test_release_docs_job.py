"""tools/release_docs_job.py and its workflow (.github/workflows/custodes-release-docs.yml): for a wrong key, an empty
balance, an unknown model, a network error and a success, what the job prints and how it ends; a refusal is found before
anything is installed and is not repeated by the schedule; no key and no full output reaches the log.

The service is a stand-in on 127.0.0.1. Its answers have the documented form (https://platform.claude.com/docs/en/api/errors);
every key in this file is made up. RELEASE_DOCS_JOB_TOOL and RELEASE_DOCS_WORKFLOW point the tests at another copy of the
tool or of the workflow (a weakened one).
"""
from __future__ import annotations

import http.server
import importlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = Path(os.environ.get("RELEASE_DOCS_JOB_TOOL", REPO / "tools" / "release_docs_job.py"))
WORKFLOW = Path(os.environ.get("RELEASE_DOCS_WORKFLOW",
                               REPO.parent / ".github" / "workflows" / "custodes-release-docs.yml"))
needs_workflow = pytest.mark.skipif(not WORKFLOW.is_file(), reason="the workflow is not part of the custodes mirror")

KEY = "sk-ant-api03-" + "MadeUp0Key" * 9 + "-AA"     # made up
MODEL = "claude-opus-5-5"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_docs_job_under_test", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


job = _load()


def error(kind: str, message: str, **details: str) -> bytes:
    err: dict[str, Any] = {"type": kind, "message": message}
    if details:
        err["details"] = details
    return json.dumps({"type": "error", "error": err, "request_id": "req_011CSHoEeqs5C35K2UUqR7Fy"}).encode()


LOW = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."
MESSAGE = json.dumps({"type": "message", "role": "assistant", "content": [{"type": "text", "text": "ok"}],
                      "stop_reason": "max_tokens"}).encode()


class Service(http.server.ThreadingHTTPServer):
    """The stand-in: one answer, and what it was asked."""
    answer: tuple[int, bytes] = (200, MESSAGE)
    seen: list[tuple[str, dict[str, str], dict[str, Any]]]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        srv = self.server
        assert isinstance(srv, Service)
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        srv.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        status, answer = srv.answer
        self.send_response(status)
        if status == 302:
            self.send_header("location", srv.url + "/elsewhere")
        self.send_header("content-length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def do_GET(self) -> None:
        srv = self.server
        assert isinstance(srv, Service)
        srv.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, {}))
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.fixture
def service() -> Iterator[Service]:
    srv = Service(("127.0.0.1", 0), Handler)
    srv.seen = []
    t = threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    rc = job.main(args)
    out = capsys.readouterr()
    assert out.err == ""
    return rc, out.out


def check(url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, dict[str, Any]]:
    f = tmp_path / "o" / "outcome.json"
    rc, out = run(["account", "--url", url, "--model", MODEL, "--outcome", str(f)], capsys)
    return rc, out, json.loads(f.read_text(encoding="utf-8"))


# ---- the account -----------------------------------------------------------------------------------------------------

REFUSED = [
    ("wrong key", 401, error("authentication_error", "invalid x-api-key"), "HTTP 401, authentication_error: invalid x-api-key"),
    ("empty balance", 400, error("invalid_request_error", LOW), "Your credit balance is too low"),
    ("billing", 402, error("billing_error", "Check your payment details"), "HTTP 402, billing_error"),
    ("no permission", 403, error("permission_error", "100% closed"), "HTTP 403, permission_error: 100%25 closed"),
    ("unknown model", 404, error("not_found_error", f"model: {MODEL}"), f"HTTP 404, not_found_error: model: {MODEL}"),
    ("spend limit", 429, error("rate_limit_error", "You have reached your API usage limits",
                               error_code="enforced_spend_limit_reached"), "the spend limit of the account is reached"),
]
PASSING = [
    ("rate limit", 429, error("rate_limit_error", "Too many requests"), "HTTP 429"),
    ("overloaded", 529, error("overloaded_error", "Overloaded"), "HTTP 529, overloaded_error"),
    ("no JSON", 502, b"<html>bad gateway</html>", "HTTP 502, no error type: no message"),
    ("a page instead of an answer", 200, b"<html>log in</html>", "HTTP 200"),
    ("another object", 200, b'{"type": "error"}', "HTTP 200"),
    ("redirect", 302, b"", "HTTP 302"),
]


@pytest.mark.parametrize(("status", "body", "said"), [c[1:] for c in REFUSED], ids=[c[0] for c in REFUSED])
def test_a_refusal_is_an_error_with_its_reason_and_holds(
        status: int, body: bytes, said: str, service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    service.answer = (status, body)
    rc, out, kept = check(service.url, tmp_path, capsys)
    assert rc == 1 and said in out and out.startswith("::error::Nothing installed, no document changed: ")
    assert out.count("\n") == 1 and "start the workflow by hand" in out
    assert kept["hold"] is True and said.replace("%25", "%") in kept["reason"]
    assert "req_011CSHoEeqs5C35K2UUqR7Fy" in out and "MadeUp" not in out


@pytest.mark.parametrize(("status", "body", "said"), [c[1:] for c in PASSING], ids=[c[0] for c in PASSING])
def test_passing_trouble_is_an_error_without_a_hold(
        status: int, body: bytes, said: str, service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    service.answer = (status, body)
    rc, out, kept = check(service.url, tmp_path, capsys)
    assert rc == 1 and said in out and "The next scheduled run tries again" in out
    assert kept["hold"] is False
    assert len(service.seen) == 1, "a redirect is not followed: the key goes nowhere else"


def test_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    with socket.socket() as s:      # a port of this machine that nobody serves
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rc, out, kept = check(f"http://127.0.0.1:{port}", tmp_path, capsys)
    assert rc == 1 and "the Claude API could not be reached: " in out and "Connection refused" in out
    assert kept["hold"] is False


def test_an_accepted_request_is_the_smallest_one(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY + "\n")   # a trailing line break in the secret does no harm
    rc, out, kept = check(service.url, tmp_path, capsys)
    assert rc == 0 and out == f"the Claude API accepted the smallest request for {MODEL}\n"
    assert kept["hold"] is False and kept["reason"] == ""
    [(path, headers, body)] = service.seen
    assert path == "/v1/messages" and headers["x-api-key"] == KEY and headers["anthropic-version"]
    assert body["max_tokens"] == 1 and body["model"] == MODEL and len(json.dumps(body)) < 200


@pytest.mark.parametrize(("key", "said"), [
    ("", "secret ANTHROPIC_API_KEY not set"), ("  \n", "secret ANTHROPIC_API_KEY not set"),
    (KEY[:40] + "\n" + KEY[40:], "an HTTP header cannot carry"), (KEY + " x", "an HTTP header cannot carry"),
    (KEY + "\u00e9", "an HTTP header cannot carry")])
def test_a_key_that_cannot_be_sent(key: str, said: str, service: Service, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    rc, out, kept = check(service.url, tmp_path, capsys)
    assert rc == 1 and said in out and kept["hold"] is True and service.seen == [] and "MadeUp" not in out


def test_an_unforeseen_exception_gives_its_type_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def quoting(url: str, model: str, key: str) -> tuple[int, bytes]:
        raise ValueError(f"Invalid header value {key!r}")
    monkeypatch.setattr(job, "ask", quoting)
    found = job.account(job.API, MODEL, "short")
    assert found.reason == "the check of the account failed: ValueError" and found.hold is False


@pytest.mark.parametrize("url", ["https://example.com", "http://api.anthropic.com", "https://api.anthropic.com.example.com",
                                 "http://127.0.0.1:80@example.com", "http://localhost:8080"])
def test_the_key_goes_to_the_service_only(url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        job.main(["account", "--url", url, "--model", MODEL, "--outcome", str(tmp_path / "o.json")])
    assert e.value.code == 2 and "--url is the service itself" in capsys.readouterr().err


# ---- what may stand in the log ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("secret", [
    KEY, KEY[:24], "sk-proj-" + "a1B2" * 6, "Bearer " + "a1B2c3D4" * 3, "ghp_" + "a1B2" * 9, "ghs_" + "x" * 36,
    "github_pat_" + "a1B2" * 8, "xoxb-" + "1234567890-abc", "AKIA" + "ABCD1234" * 2, "eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl",
    "Zm9vYmFyYmF6cXV4" + "0011/+aa=", "0f" * 20])
def test_a_made_up_key_in_the_error_text_does_not_reach_the_output(
        secret: str, service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    text = f"the key {secret} was refused; key=\x1b[31m{secret}\x1b[0m, \"{secret}\""
    service.answer = (401, error("authentication_error", text))
    rc, out, kept = check(service.url, tmp_path, capsys)
    core = secret.removeprefix("Bearer ")
    assert rc == 1 and core not in out and core not in kept["reason"] and out.count("[key removed]") == 3
    f = tmp_path / "claude-execution-output.json"
    f.write_text(json.dumps([{"type": "result", "subtype": "success", "is_error": True, "result": text}]), encoding="utf-8")
    rc, out = run(["reason", "--result", str(f), "--outcome", str(tmp_path / "o.json")], capsys)
    assert core not in out and out.count("[key removed]") == 3 and "was refused" in out
    assert core not in (tmp_path / "o.json").read_text(encoding="utf-8")


def test_the_key_itself_is_removed_whatever_its_form() -> None:
    assert job.clean("the word plain-words was refused", "plain-words") == "the word [key removed] was refused"


def test_a_cut_does_not_uncover_a_key() -> None:
    text = "x " * ((job.LIMIT - 12) // 2) + KEY
    assert "MadeUp" not in job.clean(text) and "sk-ant" not in job.clean(text)


def test_one_line_no_control_characters_no_workflow_command() -> None:
    dirty = "a\r\n::error::b\n::add-mask::c\u2028##[command]d \x1b]0;title\x07\x00\x08\u200be\u202e" + "\x9b31m"
    s = job.clean(dirty)
    assert "\n" not in s and "\r" not in s and "::" not in s and "##[" not in s and "31m" not in s and "title" not in s
    assert all(c.isprintable() for c in s), s
    long = job.clean("word " * 1000)
    assert len(long) <= job.LIMIT + len(" [cut]") and long.endswith(" [cut]")


def test_what_helps_the_reader_stays() -> None:
    s = "There's an issue with the selected model (claude-haiku-4-5-20251001), request req_011CSHoEeqs5C35K2UUqR7Fy"
    assert job.clean(s) == s
    assert job.clean("task-list risk-taking invalid bearer token") == "task-list risk-taking invalid bearer token"


# ---- the reason of a failed update -------------------------------------------------------------------------------------

INIT = {"type": "system", "subtype": "init", "session_id": "8772364a-a26a-46e9-a6bb-df3641a7a059", "cwd": "/home/runner"}
WORK = {"type": "assistant", "message": {"content": [{"type": "text", "text": "PRIVATE WORK TEXT"}]}}


def result(**fields: Any) -> dict[str, Any]:
    return {"type": "result", "is_error": True, "subtype": "success", "num_turns": 1, "total_cost_usd": 0, **fields}


REASONS: list[tuple[str, list[dict[str, Any]], str]] = [
    ("wrong key", [INIT, {"type": "assistant", "error": "authentication_failed"},
                   result(result="Invalid API key \u00b7 Fix external API key", api_error_status=401)],
     "HTTP 401, authentication_failed: Invalid API key \u00b7 Fix external API key"),
    ("empty balance", [INIT, {"type": "assistant", "error": "billing_error"},
                       result(result="Credit balance is too low", api_error_status=400)],
     "HTTP 400, billing_error: Credit balance is too low"),
    ("unknown model", [INIT, result(result=f"There's an issue with the selected model ({MODEL}).", api_error_status=404)],
     f"HTTP 404: There's an issue with the selected model ({MODEL})."),
    ("no network", [INIT, result(result="Unable to connect to API", api_error_status=None)], "Unable to connect to API"),
    ("too many turns", [INIT, WORK, result(subtype="error_max_turns", errors=["Reached maximum number of turns (120)"])],
     "error_max_turns: Reached maximum number of turns (120)"),
    ("no texts", [INIT, WORK, result(subtype="error_during_execution", result="PRIVATE WORK TEXT")],
     "error_during_execution: no text given"),
    ("no error", [INIT, WORK, result(is_error=False, result="PRIVATE WORK TEXT")], "the action's result is no error"),
    ("no result", [INIT, WORK], "the update ended without a result"),
    ("empty", [], "holds no entry"),
    ("another kind", [INIT, result(subtype="PRIVATE WORK TEXT", errors=["x"])], "a result of unknown kind: x"),
    ("another category", [INIT, {"type": "assistant", "error": "PRIVATE WORK TEXT"}, result(result="y")], "stopped: y"),
]


@pytest.mark.parametrize(("entries", "said"), [c[1:] for c in REASONS], ids=[c[0] for c in REASONS])
def test_only_the_error_text_of_the_last_entry_is_printed(
        entries: list[dict[str, Any]], said: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f, o = tmp_path / "claude-execution-output.json", tmp_path / "outcome.json"
    f.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    rc, out = run(["reason", "--result", str(f), "--outcome", str(o)], capsys)
    assert rc == 0 and out.startswith("::error::The update stopped: ") and said in out and out.count("\n") == 1
    assert "PRIVATE" not in out and "8772364a" not in out and "/home/runner" not in out
    kept = json.loads(o.read_text(encoding="utf-8"))
    assert kept["hold"] is True and said.removeprefix("stopped: ") in kept["reason"]


@pytest.mark.parametrize(("content", "said"), [(None, "left no result file"), ("[{", "cannot be read"),
                                              ('{"type": "result"}', "holds no entry"), ("[1, null]", "without a result")])
def test_a_missing_or_broken_result_file(content: str | None, said: str, tmp_path: Path,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "claude-execution-output.json"
    if content is not None:
        f.write_text(content, encoding="utf-8")
    rc, out = run(["reason", "--result", str(f), "--outcome", str(tmp_path / "o.json")], capsys)
    assert rc == 0 and said in out and out.startswith("::error::")


# ---- the schedule waits, as an error ---------------------------------------------------------------------------------

RUN = "https://github.com/JewJitsu11B/Liorhybrid/actions/runs/51304367251"


def close(o: Path, status: str, update: str, capsys: pytest.CaptureFixture[str], version: str = "0.1.8.3") -> str:
    rc, out = run(["close", "--outcome", str(o), "--version", version, "--run", RUN, "--status", status,
                   "--update", update], capsys)
    assert rc == 0
    return out


def held(o: Path, version: str, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    return run(["held", "--outcome", str(o), "--version", version], capsys)


def test_a_refused_version_waits_with_the_known_reason(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    service.answer = (400, error("invalid_request_error", LOW))
    o = tmp_path / "o" / "outcome.json"
    check(service.url, tmp_path, capsys)
    close(o, "failure", "skipped", capsys)
    for _ in range(3):      # every scheduled run, not only the first
        rc, out = held(o, "0.1.8.3", capsys)
        assert rc == 1 and out.startswith("::error::The documents are not updated for 0.1.8.3, and this run did not try")
        assert "credit balance is too low" in out and RUN in out and "start the workflow by hand" in out
    for other in ("0.1.8.30", "0.1.8", "0.1.9"):
        assert held(o, other, capsys) == (0, f"no hold for version {other}\n")


@pytest.mark.parametrize(("status", "update", "hold"), [
    ("failure", "failure", True), ("failure", "success", True), ("cancelled", "cancelled", True),
    ("failure", "skipped", False), ("cancelled", "", False), ("success", "success", False)])
def test_an_attempt_that_had_begun_holds_too(status: str, update: str, hold: bool, tmp_path: Path,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    """Without this, a failed check after the update would pay for a new update every hour."""
    o = tmp_path / "outcome.json"
    job.write(o, job.Outcome(False, ""))    # what the accepted account check left
    close(o, status, update, capsys)
    assert held(o, "0.1.8.3", capsys)[0] == (1 if hold else 0)


def test_passing_trouble_and_a_success_lift_an_older_hold(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    o = tmp_path / "outcome.json"
    job.write(o, job.Outcome(False, "the Claude API could not be reached: timed out"))
    assert "no hold (the Claude API could not be reached" in close(o, "failure", "skipped", capsys)
    assert held(o, "0.1.8.3", capsys)[0] == 0
    job.write(o, job.Outcome(True, "refused"))
    close(o, "success", "success", capsys)
    assert held(o, "0.1.8.3", capsys)[0] == 0


@pytest.mark.parametrize("content", [None, "", "[]", '{"hold": "yes", "reason": "x"}', '{"hold": true}'])
def test_no_readable_outcome_means_one_more_attempt(content: str | None, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    o = tmp_path / "outcome.json"
    if content is not None:
        o.write_text(content, encoding="utf-8")
    assert held(o, "0.1.8.3", capsys)[0] == 0


def test_a_kept_outcome_is_cleaned_again(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    o = tmp_path / "outcome.json"
    o.write_text(json.dumps({"hold": True, "reason": f"a\n::error::{KEY}", "version": "0.1.8.3", "run": f"x {KEY}",
                             "time": KEY}), encoding="utf-8")
    rc, out = held(o, "0.1.8.3", capsys)
    assert rc == 1 and "MadeUp" not in out and out.count("\n") == 1 and out.count("::") == 2


# ---- the workflow --------------------------------------------------------------------------------------------------------

def workflow() -> dict[str, Any]:
    data: dict[str, Any] = importlib.import_module("yaml").safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return data


def steps(name: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = workflow()["jobs"][name]["steps"]
    return found


def index(name: str, which: str) -> int:
    return next(i for i, s in enumerate(steps(name)) if which in (s.get("name"), s.get("id")))


@needs_workflow
def test_every_run_block_is_valid_shell_without_an_expression() -> None:
    blocks = [s["run"] for j in workflow()["jobs"].values() for s in j["steps"] if "run" in s]
    assert len(blocks) == 9
    for b in blocks:
        r = subprocess.run(["bash", "-n"], input=b, text=True, capture_output=True)
        assert r.returncode == 0, r.stderr
        assert "${{" not in b, "an expression inside a script is pasted text; it belongs in env"


@needs_workflow
def test_the_account_is_asked_before_anything_is_installed_and_the_key_stays_in_two_steps() -> None:
    update = steps("update")
    ask, tex = index("update", "The account accepts work"), index("update", "TeX, pandoc, poppler")
    assert ask < tex and all("apt-get" not in s.get("run", "") for s in update[:ask + 1])
    assert "if" not in update[ask] and "continue-on-error" not in update[ask]
    holders = [s.get("name") for s in update if "secrets.ANTHROPIC_API_KEY" in json.dumps(s)]
    assert holders == ["The account accepts work", "Update the documents (Claude)"]
    assert "secrets." not in json.dumps(steps("detect")) and "secrets." not in json.dumps(
        {k: v for k, v in workflow()["jobs"]["update"].items() if k != "steps"})


@needs_workflow
def test_the_action_hides_its_output_and_the_reason_follows() -> None:
    update = steps("update")
    act, why = index("update", "claude"), index("update", "Why the update stopped")
    assert not {"show_full_output", "display_report"} & set(update[act]["with"])
    assert re.fullmatch(r"anthropics/claude-code-action@[0-9a-f]{40}", update[act]["uses"])
    assert why == act + 1 and update[why]["if"] == "failure() && steps.claude.outcome == 'failure'"
    assert '--result "$RUNNER_TEMP/claude-execution-output.json"' in update[why]["run"]
    model = workflow()["jobs"]["update"]["env"]["MODEL"]
    assert "--model ${{ env.MODEL }} " in update[act]["with"]["claude_args"] and model.startswith("claude-")
    assert '--model "$MODEL"' in update[index("update", "The account accepts work")]["run"]


@needs_workflow
def test_the_outcome_is_kept_always_and_read_by_the_schedule_only() -> None:
    update, detect = steps("update"), steps("detect")
    keep, last, wait = update[-1], detect[-2], detect[-1]
    assert update[-2]["if"] == keep["if"] == "always()"
    assert last["if"] == wait["if"] == ("steps.v.outputs.run == 'true' && github.event_name == 'schedule' &&"
                                        " github.run_attempt == 1")
    assert "continue-on-error" not in wait and "|| true" not in wait["run"]
    assert keep["with"]["path"] == last["with"]["path"] == "${{ runner.temp }}/release-docs-outcome"
    assert keep["with"]["key"] == "release-docs-outcome-v${{ env.VERSION }}-${{ github.run_id }}-${{ github.run_attempt }}"
    assert last["with"]["restore-keys"] == "release-docs-outcome-v${{ steps.v.outputs.version }}-"
    pins = {s["uses"].split("@")[1] for s in (keep, last)}
    assert len(pins) == 1 and re.fullmatch(r"[0-9a-f]{40}", pins.pop())
    assert workflow()["permissions"] == {"contents": "write", "pull-requests": "write"}


def shell(block: str, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """One run block as the runner starts it (bash -e), with an environment of its own."""
    return subprocess.run(["bash", "-e", "-c", block], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@needs_workflow
@pytest.mark.parametrize(("answer", "ends"), [
    ((401, error("authentication_error", "invalid x-api-key")), "held"),
    ((400, error("invalid_request_error", LOW)), "held"),
    ((404, error("not_found_error", f"model: {MODEL}")), "held"),
    ((529, error("overloaded_error", "Overloaded")), "again"),
    ((200, MESSAGE), "update refused"), ((200, MESSAGE), "check failed"), ((200, MESSAGE), "done")])
def test_the_blocks_of_the_workflow_run_one_after_the_other(
        answer: tuple[int, bytes], ends: str, service: Service, tmp_path: Path) -> None:
    """The scripts of the workflow as they stand in it, against the stand-in: what the job prints, how it ends, and
    what the next scheduled run does. Only the address of the service is added, by a stand-in for python3."""
    service.answer = answer
    root, temp, bin_ = tmp_path / "root", tmp_path / "temp", tmp_path / "bin"
    (root / "custodes" / "tools").mkdir(parents=True)
    temp.mkdir()
    bin_.mkdir()
    shutil.copy(TOOL, root / "custodes" / "tools" / "release_docs_job.py")
    (bin_ / "python3").write_text(f'#!/bin/bash\n[ "$2" = account ] && set -- "$@" --url {service.url}\n'
                                  f'exec "{sys.executable}" "$@"\n', encoding="utf-8")
    (bin_ / "python3").chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "RUNNER_TEMP": str(temp), "VERSION": "0.1.8.3", "MODEL": MODEL,
           "PYTHONDONTWRITEBYTECODE": "1"}
    update, detect = steps("update"), steps("detect")
    log = ""

    r = shell(update[index("update", "The account accepts work")]["run"], root, {**env, "ANTHROPIC_API_KEY": KEY})
    log += r.stdout + r.stderr
    status, outcome = ("success", "success") if r.returncode == 0 else ("failure", "skipped")
    assert (r.returncode == 0) == (answer[0] == 200)
    if ends == "update refused":
        status, outcome = "failure", "failure"
        (temp / "claude-execution-output.json").write_text(json.dumps(
            [INIT, WORK, result(result=f"Credit balance is too low for {KEY}", api_error_status=400)]), encoding="utf-8")
        r = shell(update[index("update", "Why the update stopped")]["run"], root, env)
        assert r.returncode == 0 and "HTTP 400: Credit balance is too low for [key removed]" in r.stdout
        log += r.stdout + r.stderr
    if ends == "check failed":
        status = "failure"
    r = shell(update[-2]["run"], root, {**env, "JOB": status, "UPDATE": outcome, "RUN": RUN})
    assert r.returncode == 0, r.stderr
    log += r.stdout + r.stderr
    r = shell(detect[-1]["run"], root, env)
    log += r.stdout + r.stderr
    assert r.returncode == (0 if ends in ("again", "done") else 1)
    assert ("::error::The documents are not updated for 0.1.8.3" in r.stdout) == (r.returncode == 1)
    assert "MadeUp" not in log and "PRIVATE" not in log and "Traceback" not in log
