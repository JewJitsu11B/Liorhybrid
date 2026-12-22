"""Times and durations (v0.1.9 step K6): a stored time is UTC with its marker, a shown time is in the system's own
zone and names it, a duration comes from a clock that is never set, and the lines already in the incident log and
the timing ledger still read and are not rewritten.

Every test runs in a zone that is neither UTC nor Arizona, so a time taken from the wrong zone cannot pass by
chance, and the wall clock the durations must not use jumps by an hour at each reading."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import incidents, selftest, timings  # noqa: E402
from tools import selftest_advanced as sa  # noqa: E402

UTC = dt.timezone.utc
HOUR = 3600.0
needs_time = pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="needs /usr/bin/time")


@pytest.fixture(autouse=True)
def tokyo(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """The system zone of the test, inherited by the commands it starts: JST, nine hours ahead of UTC."""
    with monkeypatch.context() as m:
        m.setenv("TZ", "JST-9")
        time.tzset()
        yield
    time.tzset()


class JumpingClock:
    """A wall clock that is set forward by an hour between any two readings."""
    def __init__(self) -> None:
        self.t = 1.7e9

    def __call__(self) -> float:
        self.t += HOUR
        return self.t


def log() -> Path:
    return Path(os.environ["CUSTODES_INCIDENTS"])


def last_line() -> dict[str, object]:
    d: dict[str, object] = json.loads(log().read_text(encoding="utf-8").splitlines()[-1])
    return d


def is_now(iso: object) -> bool:
    t = dt.datetime.fromisoformat(str(iso))
    return t.utcoffset() == dt.timedelta(0) and abs((dt.datetime.now(UTC) - t).total_seconds()) < 120


# --------------------------------------------------------------------------------------------- the incident log

def test_new_incident_lines_are_stored_in_utc() -> None:
    a = incidents.add({"phase": "gate", "category": "E-RES", "what": "one"})
    assert last_line() == a and str(a["time"]).endswith("+00:00") and is_now(a["time"])
    assert str(a["id"])[4:12] == str(a["time"])[:10].replace("-", "")       # the id's day is the stored day
    incidents.resolve(str(a["id"]), fix="f", refs=["PR 1"])
    r = last_line()
    assert r["event"] == "fixed" and str(r["time"]).endswith("+00:00") and is_now(r["time"])


@pytest.mark.parametrize(("given", "stored"), [
    ("2026-12-22T05:00:00", "2026-12-21T20:00:00+00:00"),          # no zone: the system's (JST)
    ("2026-12-22 05:00", "2026-12-21T20:00:00+00:00"),
    ("2026-12-22T05:00:00-07:00", "2026-12-22T12:00:00+00:00"),
    ("2026-12-22T05:00:00Z", "2026-12-22T05:00:00+00:00"),
    ("2026-12-22", "2026-12-22"),                                  # a day is not a clock time
])
def test_a_given_time_is_stored_in_utc_or_as_a_day(given: str, stored: str) -> None:
    assert incidents.main(["add", "--phase", "gate", "--category", "E-RES", "--what", "w", "--time", given,
                           "--detected", given]) == 0
    assert (last_line()["time"], last_line()["detected"]) == (stored, stored)


def test_text_is_kept_as_detected_and_refused_as_time() -> None:
    incidents.add({"phase": "gate", "category": "E-RES", "what": "w", "detected": "pytest first run"})
    assert last_line()["detected"] == "pytest first run"
    with pytest.raises(incidents.IncidentError, match="not an ISO day or time"):
        incidents.add({"phase": "gate", "category": "E-RES", "what": "w", "time": "this morning"})


def test_the_report_shows_the_system_zone() -> None:
    m = re.search(r"generated (\S+ \S+) JST\.", incidents.report([]))
    assert m is not None
    shown = dt.datetime.fromisoformat(m.group(1) + "+09:00")
    assert abs((dt.datetime.now(UTC) - shown).total_seconds()) < 120


OLD_LINES = "".join(json.dumps(d) + "\n" for d in (      # the three forms of `time` in the log before v0.1.9
    {"schema": incidents.SCHEMA, "id": "INC-20261216-01", "time": "2026-12-16", "phase": "gate",
     "category": "E-SEM", "what": "a day only", "detected": "pytest first run"},
    {"schema": incidents.SCHEMA, "id": "INC-20261218-01", "time": "2026-12-18T10:00:00-07:00", "phase": "gate",
     "category": "E-RES", "what": "Arizona time", "detected": "2026-12-18T10:05-07:00"},
    {"schema": incidents.RESOLUTION_SCHEMA, "id": "INC-20261218-01", "event": "fixed",
     "time": "2026-12-18T11:00:00-07:00", "fix": "f", "refs": ["PR 1"]}))


def test_old_incident_lines_still_read_and_are_not_rewritten() -> None:
    log().parent.mkdir(parents=True, exist_ok=True)
    log().write_text(OLD_LINES, encoding="utf-8")
    incidents.add({"phase": "gate", "category": "E-RES", "what": "new"})
    incidents.verify("INC-20261218-01", evidence="test_x")
    assert log().read_text(encoding="utf-8").startswith(OLD_LINES)
    lines, bad = incidents.read_lines(log())
    assert bad == [] and len(lines) == 5
    lcs = incidents.lifecycles(lines)
    old = lcs["INC-20261218-01"]
    noon_utc = dt.datetime(2026, 12, 18, 18, 0, tzinfo=UTC)
    assert old.status == "verified" and incidents.fix_lag_s(old) == 55 * 60
    assert incidents.age_s(old, noon_utc) == HOUR
    # a day without a zone is still an Arizona day, whatever the system's zone
    assert incidents.age_s(lcs["INC-20261216-01"], dt.datetime(2026, 12, 16, 8, 0, tzinfo=UTC)) == HOUR


# ---------------------------------------------------------------------------------------------- the timing wrapper

def wrapped(tmp: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """tools/timed.sh with a `date` first on PATH whose epoch seconds jump by an hour at each reading."""
    fake = tmp / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "date").write_text(
        '#!/bin/bash\ncase "$*" in *%s*) n=$(cat "$0.n" 2>/dev/null || echo 0); echo $((n + 1)) > "$0.n"\n'
        '  echo "$((1700000000 + n * 3600)).000000000" ;;\n*) PATH="${PATH#*:}" exec date "$@" ;; esac\n',
        encoding="utf-8")
    (fake / "date").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "HOME": str(tmp), "CUSTODES_PYTHON": sys.executable,
           "CUSTODES_BUDGET_NOCAP": "1"}
    return subprocess.run(["bash", str(REPO / "tools" / "timed.sh"), *args], capture_output=True, text=True, env=env,
                          check=False, timeout=120)


@needs_time
def test_wrapper_durations_ignore_the_wall_clock_and_old_rows_still_count(tmp_path: Path) -> None:
    ledger = timings.ledger_path()
    old = json.dumps({"schema": timings.SCHEMA, "kind": "run", "time": "2026-12-17T10:00:00+00:00", "id": "clk",
                      "variant": "", "seconds": 5.123, "rc": 0, "wait_s": 0.0, "peak_kb": None, "commit": "",
                      "branch": "", "host": "h", "note": ""}) + "\n"
    ledger.write_text(old, encoding="utf-8")
    r = wrapped(tmp_path, "clk", "--lock", "--", "sleep", "0.3")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ledger.read_text(encoding="utf-8").startswith(old)
    first, row = timings.load(ledger)
    assert first["seconds"] == 5.123 and timings.estimate("clk", "", ledger)[1] == 2
    assert 0.25 <= float(str(row["seconds"])) < 60 and 0 <= float(str(row["wait_s"])) < 60, row
    assert is_now(row["time"])


@needs_time
def test_wrapper_run_id_is_utc_with_its_marker(tmp_path: Path) -> None:
    assert wrapped(tmp_path, "ser", "--", "sh", "-c", "kill -9 $$").returncode == 137
    assert wrapped(tmp_path, "ser", "--", "true").returncode == 0
    v = last_line()
    m = re.fullmatch(r"timed-ser-(\d{8}T\d{6})Z", str(v["run_id"]))
    assert v["event"] == "verified" and m is not None, v
    assert is_now(dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC).isoformat())


# -------------------------------------------------------------------------------------------------- the self-tests

def test_selftest_duration_ignores_the_wall_clock_and_its_report_names_the_zone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = JumpingClock()

    class Wall(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> Wall:
            return cls.fromtimestamp(clock(), tz)

    def run(exe: str, root: str | None, layer: str, path: Path) -> selftest.LayerOut:
        return {"exit": 0, "msg": ""}

    def env_checks(exe: str) -> list[selftest.EnvRow]:
        return [{"check": "bundled known-correct certificates", "ok": True, "detail": ""}]
    monkeypatch.setattr(selftest, "datetime", SimpleNamespace(datetime=Wall, date=dt.date))
    monkeypatch.setattr(selftest, "time", SimpleNamespace(time=clock, monotonic=time.monotonic))
    monkeypatch.setattr(selftest, "_run", run)
    monkeypatch.setattr(selftest, "_env_checks", env_checks)
    assert selftest.main(["--exe", "x", "--no-kernel", "--quiet", "--out", str(tmp_path)]) in (0, 1)
    res = json.loads((tmp_path / "custodiet-selftest-results.json").read_text(encoding="utf-8"))
    assert 0 <= res["summary"]["seconds"] < 600
    head = (tmp_path / "custodiet-selftest-report.md").read_text(encoding="utf-8").split("Executable tested")[0]
    assert re.search(r"\| \d{4}-\d\d-\d\d \d\d:\d\d JST \|", head), head


def test_advanced_selftest_command_time_ignores_the_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sa, "time", SimpleNamespace(time=JumpingClock(), monotonic=time.monotonic))
    rc, out, secs = sa.sh([sys.executable, "-c", "print('ran')"])
    assert (rc, out) == (0, "ran\n") and 0 < secs < 600
