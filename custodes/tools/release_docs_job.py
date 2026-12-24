"""The hourly documentation job (.github/workflows/custodes-release-docs.yml): it says why it stops, stops before it
installs anything when the service refuses, and does not repeat a refused attempt every hour.

    python tools/release_docs_job.py account --model M --outcome F           one smallest request to the service
    python tools/release_docs_job.py reason --result R --outcome F           the error text of a failed update
    python tools/release_docs_job.py close --outcome F --version V --run URL --status S --update U
    python tools/release_docs_job.py held --outcome F --version V            may the schedule try again?

Standard library only: the job runs it before it installs anything, with the runner's own Python.

account   Sends POST /v1/messages with max_tokens 1 (the key comes from the environment variable
          ANTHROPIC_API_KEY, never from an argument). Documented answers:
          https://platform.claude.com/docs/en/api/errors. What it can see: a missing, wrong, revoked or expired key
          (401), a billing problem (402), an empty credit balance and a reached spend limit (the service refuses the
          request and says so), a key without permission (403), a model the account cannot use (404), a service that
          cannot be reached. What it cannot see: how much is left. An account that can still pay for this request of
          one token can run dry in the middle of the update; `reason` reports that case. A cheaper call would see
          less: GET /v1/models/{model} and token counting are free, and the documentation does not say that they
          refuse an account with an empty balance.
reason    Reads the file the pinned action leaves behind. At anthropics/claude-code-action bbf0250c, the file
          base-action/src/execution-file.ts writes every message of the run as one JSON list to
          $RUNNER_TEMP/claude-execution-output.json, and base-action/src/run-claude-sdk.ts prints only a summary
          without the text. The last entry has type "result". With subtype "success" and is_error true its field
          `result` holds the error text and `api_error_status` the HTTP status; with an error subtype the field
          `errors` holds a list of texts. Nothing else of the file is printed.
close     Completes the outcome of the attempt; the workflow keeps it in the Actions cache under the version.
held      Exit 1 with the known reason when the last attempt for this version was refused, or stopped after the update
          had begun (each attempt costs money). It is an error every time, never a pass. A new version has no outcome
          yet, and a run started by hand does not ask.

Two kinds of trouble. Refused: a person has to act, so the schedule waits. Passing (network, HTTP 408, 409, 429
without the spend-limit code, 5xx): the job ends in an error too, and the next scheduled run tries again.

Every printed text passes clean(): control characters removed, the key itself and everything of the form of a key
replaced, workflow commands made harmless, at most 300 characters of a text that comes from outside.

Exit codes: 0 accepted, written or not held; 1 an error, said in one line; 2 wrong arguments.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

API = "https://api.anthropic.com"
API_VERSION = "2026-10-21"
KEY_VARIABLE = "ANTHROPIC_API_KEY"
LIMIT = 300
MASK = "[key removed]"
TIMEOUT_S = 60
# HTTP statuses after which the same request can succeed later without anyone acting
PASSING = frozenset({408, 409, 429})
SPEND_LIMIT = "enforced_spend_limit_reached"
HINTS = {
    400: "the service did not take the request; an empty credit balance or a reached spend limit is answered this way too",
    401: "the key is wrong, revoked or expired",
    402: "a billing problem of the account",
    403: "the key has no permission for this",
    404: "the model does not exist or is not open to this account",
    429: "the spend limit of the account is reached",
}
# The categories an assistant message can carry (Agent SDK reference, SDKAssistantMessageError) and the subtypes of a
# result (SDKResultMessage): names of the interface, so they may be printed; anything else is not.
CATEGORIES = frozenset({
    "authentication_failed", "oauth_org_not_allowed", "account_on_hold", "billing_error", "rate_limit", "overloaded",
    "invalid_request", "model_not_found", "server_error", "max_output_tokens", "cloud_credential_error", "unknown"})
SUBTYPES = frozenset({
    "success", "error_max_turns", "error_during_execution", "error_max_budget_usd",
    "error_max_structured_output_retries"})

_ANSI = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b[@-Z\\-_]")
_KEYS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)sk-ant-[A-Za-z0-9_-]*"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"gh[a-z]_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+"),
    re.compile(r"xox[a-z]-[A-Za-z0-9-]+"),
    re.compile(r"(?:AKIA|ASIA)[A-Z0-9]{8,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*"),
)
_LONG = re.compile(r"[A-Za-z0-9_+/=-]{20,}")
_RUN = re.compile(r"https://github\.com/[A-Za-z0-9_.-]{1,60}/[A-Za-z0-9_.-]{1,100}/actions/runs/\d{1,20}")
_NO_KEY = re.compile(r"req_[A-Za-z0-9]{8,40}|claude-[a-z0-9-]{1,40}")   # a request number and a model name


@dataclass(frozen=True)
class Outcome:
    """What one attempt left for the next scheduled run."""
    hold: bool
    reason: str
    version: str = ""
    run: str = ""
    time: str = ""


def clean(text: str, key: str = "", limit: int = LIMIT) -> str:
    """`text` as it may stand in a public log: one line, no control characters, no key, no workflow command."""
    s = _ANSI.sub("", text)
    s = "".join(" " if c in "\t\n\r\x0b\x0c\x85\u2028\u2029" else c for c in s)
    s = "".join(c for c in s if not unicodedata.category(c).startswith("C"))
    if key.strip():
        s = s.replace(key.strip(), MASK)
    for pattern in _KEYS:
        s = pattern.sub(MASK, s)

    def long(m: re.Match[str]) -> str:
        run = m.group(0)
        return run if _NO_KEY.fullmatch(run) or not any(c.isdigit() for c in run) else MASK

    s = _LONG.sub(long, s)
    s = s.replace("::", ": :").replace("##[", "# #[")
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit].rstrip() + " [cut]"


def link(text: str) -> str:
    """The address of a run, whose number and owner would look like a key to clean()."""
    return text if _RUN.fullmatch(text) else clean(text)


def say(kind: str, text: str) -> None:
    """One line for the log; `kind` error makes it an annotation of the run. `text` has been through clean()."""
    print(f"::{kind}::{text.replace('%', '%25')}" if kind else text, flush=True)


def write(path: Path, outcome: Outcome) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(outcome), indent=1) + "\n", encoding="utf-8")


def read(path: Path) -> Outcome | None:
    """The outcome in `path`, every text cleaned again; None when there is none that can be read."""
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    d = cast("dict[str, Any]", data)
    if not isinstance(d.get("hold"), bool) or not isinstance(d.get("reason"), str):
        return None
    return Outcome(hold=d["hold"], reason=clean(d["reason"], limit=3 * LIMIT), version=clean(str(d.get("version", ""))),
                   run=link(str(d.get("run", ""))), time=clean(str(d.get("time", ""))))


# ---- account -------------------------------------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an answer, not a new address: the key goes to the service and nowhere else."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str,
                         headers: http.client.HTTPMessage, newurl: str) -> urllib.request.Request | None:
        return None


def address_ok(url: str) -> bool:
    """The service itself, or a stand-in on this machine (the tests)."""
    return url == API or re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", url) is not None


def ask(url: str, model: str, key: str) -> tuple[int, bytes]:
    """(HTTP status, body) of the smallest request; raises OSError or HTTPException when there is no answer."""
    body = json.dumps({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "Reply: ok"}]})
    req = urllib.request.Request(url + "/v1/messages", data=body.encode(), method="POST", headers={
        "x-api-key": key, "anthropic-version": API_VERSION, "content-type": "application/json"})
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=TIMEOUT_S) as r:
            return int(r.status), r.read(1_000_000)
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read(1_000_000)


def _table(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def judge(status: int, body: bytes, key: str) -> Outcome | None:
    """None when the service accepted the request, else what it said and whether the schedule has to wait."""
    try:
        data = _table(json.loads(body.decode("utf-8", "replace")))
    except ValueError:
        data = {}
    if status == 200 and data.get("type") == "message":
        return None
    err = _table(data.get("error"))
    kind = clean(str(err.get("type", "no error type")), key)
    said = clean(str(err.get("message", "no message")), key)
    number = clean(str(data.get("request_id", "none")), key)
    spend = _table(err.get("details")).get("error_code") == SPEND_LIMIT
    if 400 <= status < 500 and (status not in PASSING or (status == 429 and spend)):
        hint = HINTS.get(status, "the service did not take the request")
        return Outcome(True, f"the Claude API refused the smallest request with HTTP {status}, {kind}: {said}"
                             f" ({hint}; request {number})")
    return Outcome(False, f"the Claude API gave no usable answer: HTTP {status}, {kind}: {said} (request {number})")


def account(url: str, model: str, key: str) -> Outcome | None:
    """None when the account accepts work, else the outcome. Never raises, and never lets an exception's own text out
    where that text could quote the key."""
    key = key.strip()
    if not key:
        return Outcome(True, f"secret {KEY_VARIABLE} not set: Settings > Secrets and variables > Actions")
    if not key.isascii() or not key.isprintable() or " " in key:
        return Outcome(True, f"secret {KEY_VARIABLE} holds a character that an HTTP header cannot carry, such as a"
                             " line break or a space: set it again")
    try:
        status, body = ask(url, model, key)
    except urllib.error.URLError as e:
        return Outcome(False, f"the Claude API could not be reached: {clean(str(e.reason), key)}")
    except (OSError, http.client.HTTPException) as e:
        return Outcome(False, f"the Claude API could not be reached: {clean(str(e), key) or type(e).__name__}")
    except Exception as e:   # the type only: the text of an unforeseen error is not known to be harmless
        return Outcome(False, f"the check of the account failed: {type(e).__name__}")
    return judge(status, body, key)


# ---- reason --------------------------------------------------------------------------------------------------------

def reason(path: Path) -> str:
    """The error text of the last entry of the action's result file, or why there is none."""
    try:
        data: object = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return "the action left no result file: it stopped before the update began, see its step"
    except ValueError:
        return "the action's result file cannot be read"
    entries = [_table(e) for e in cast("list[object]", data)] if isinstance(data, list) else []
    if not entries:
        return "the action's result file holds no entry"
    last = entries[-1]
    category = next((str(e["error"]) for e in reversed(entries)
                     if e.get("type") == "assistant" and e.get("error") in CATEGORIES), "")
    if last.get("type") != "result":
        return "the update ended without a result" + (f" ({category})" if category else "")
    subtype = str(last.get("subtype")) if last.get("subtype") in SUBTYPES else "a result of unknown kind"
    if subtype == "success" and last.get("is_error") is not True:
        return "the action's result is no error; it stopped afterwards, see its step"
    status = last.get("api_error_status")
    marks = [subtype] if subtype != "success" else []
    marks += [f"HTTP {status}"] if isinstance(status, int) and not isinstance(status, bool) else []
    marks += [category] if category else []
    errors = last.get("errors")
    texts = [last["result"]] if isinstance(last.get("result"), str) else []
    if subtype != "success":   # `result` is an error text only beside is_error; an error subtype has `errors`
        texts = [t for t in cast("list[object]", errors) if isinstance(t, str)][-3:] if isinstance(errors, list) else []
    text = clean("; ".join(cast("list[str]", texts))) or "no text given"
    return (f"{', '.join(marks)}: " if marks else "") + text


# ---- the four commands ---------------------------------------------------------------------------------------------

def closed(before: Outcome | None, status: str, update: str) -> Outcome:
    """The outcome of the whole attempt: what a step wrote, else what the states of the job say."""
    if status == "success":
        return Outcome(False, "")
    if before is not None and before.reason:
        return before
    if update in ("success", "failure", "cancelled"):
        return Outcome(True, f"the job stopped after the update had begun (job {clean(status)}, update {update})")
    return Outcome(False, "the job stopped before the update began")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The hourly documentation job: why it stops and when it waits.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = {name: sub.add_parser(name) for name in ("account", "reason", "close", "held")}
    for q in p.values():
        q.add_argument("--outcome", required=True, type=Path)
    p["account"].add_argument("--model", required=True)
    p["account"].add_argument("--url", default=API, help="the service, or a stand-in on 127.0.0.1")
    p["reason"].add_argument("--result", required=True, type=Path)
    for name in ("close", "held"):
        p[name].add_argument("--version", required=True)
    for option in ("--run", "--status", "--update"):
        p["close"].add_argument(option, required=True)
    a = ap.parse_args(argv)

    if a.command == "account":
        if not address_ok(a.url):
            ap.error("--url is the service itself or http://127.0.0.1:PORT")
        found = account(a.url, a.model, os.environ.get(KEY_VARIABLE, ""))
        write(a.outcome, found or Outcome(False, ""))
        if found is None:
            say("", f"the Claude API accepted the smallest request for {clean(a.model)}")
            return 0
        after = ("The schedule waits: after the cause is removed, start the workflow by hand"
                 if found.hold else "The next scheduled run tries again")
        say("error", f"Nothing installed, no document changed: {found.reason}. {after}.")
        return 1
    if a.command == "reason":
        text = reason(a.result)
        write(a.outcome, Outcome(True, f"the update stopped: {text}"))
        say("error", f"The update stopped: {text}")
        return 0   # the job has already failed at the action; this step only says why
    if a.command == "close":
        o = closed(read(a.outcome), a.status, a.update)
        write(a.outcome, Outcome(o.hold, o.reason, clean(a.version), link(a.run),
                                 time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        say("", f"outcome kept for version {clean(a.version)}: {'the schedule waits' if o.hold else 'no hold'}"
                + (f" ({o.reason})" if o.reason else ""))
        return 0
    o_last = read(a.outcome)
    if o_last is None or not o_last.hold or o_last.version != clean(a.version):
        say("", f"no hold for version {clean(a.version)}")
        return 0
    say("error", f"The documents are not updated for {o_last.version}, and this run did not try: the attempt of"
                 f" {o_last.time} was stopped. Known reason: {o_last.reason}. Run: {o_last.run}. After the cause is"
                 " removed, start the workflow by hand (Actions, custodes release docs, Run workflow).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
