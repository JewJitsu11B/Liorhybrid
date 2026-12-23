"""Tests for python/custodes_cert/gui.py: the real Tk window on the real display (WSLg or Xvfb), hidden and driven
from the test, with a fake registry and a fake runner (and, when present, the real runner's config).

Thread rule under test: every Tcl/Tk call must come from the main thread. The `guard` fixture wraps the
Tk interpreter object before the window is built (every widget copies `master.tk`), records the thread of
every call, and refuses calls from any other thread. The planted fault, a window whose `on_event` touches
a widget directly from the runner's worker thread, must be caught by that same assertion.

Set CUSTODES_GUI_PLANT=1 to run the main run test with the planted handler (it must then fail).
Set CUSTODES_GUI_SHOTS=<dir> to write screenshots of the main window and the report (PNG, via Xlib)."""
from __future__ import annotations

import ctypes
import ctypes.util
import datetime as dt
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import tkinter as tk  # noqa: E402

from custodes_cert import gui, overrides, toolcert  # noqa: E402

PLANT = os.environ.get("CUSTODES_GUI_PLANT") == "1"


# ------------------------------------------------------------------ fakes matching docs/plans/RUNNER_API.md

@dataclass(frozen=True)
class FakeStep:
    id: str
    group: str
    title: str
    description: str
    needs: list[str]
    est_s: int
    strict: bool = False
    scope: dict[str, list[str]] | None = None
    run_first: bool = False


@dataclass(frozen=True)
class FakeRegistry:
    steps: list[FakeStep]


@dataclass(frozen=True)
class FakeToolStatus:
    available: bool
    version: str | None
    reason: str
    setup: str


@dataclass
class FakeOutcome:
    step: str
    status: str
    elapsed_s: float
    exit_code: int | None
    summary: str
    toolcert: Path | None
    waivers: list[dict[str, str]]


@dataclass
class FakeReport:
    outcomes: list[FakeOutcome]
    exit_code: int
    report_md: Path
    report_json: Path
    strict_types: bool
    waivers: list[dict[str, str]]


STEPS = [
    FakeStep("g1", "Proof checks", "G1: forbidden tokens", "No sorry or admit in the Lean sources.",
             ["python"], 5),
    FakeStep("g0", "Proof checks", "G0: test the gates themselves", "Runs every gate on planted faults.",
             ["python"], 40, run_first=True),
    FakeStep("g8", "Proof checks", "G8: tools used in scope", "Every tool run certificate is in scope.",
             ["python"], 2),
    FakeStep("z3", "Independent systems", "Z3 decides the claims", "Z3 re-decides each claim.",
             ["python", "z3"], 30, scope={"paths": ["python/gen_x.py"], "families": ["farkas"]}),
    FakeStep("sage_homology", "Independent systems", "SageMath homology", "Sage recomputes homology.",
             ["python", "sage"], 120),
    FakeStep("mypy", "Code quality", "mypy: static types (strict)", "Strict type check.",
             ["python", "mypy"], 60, strict=True),
    FakeStep("selftest", "Self-tests", "Self-test", "The basic self-test.", ["python"], 10),
]
TOOLS = {
    "python": FakeToolStatus(True, "3.14.11", "", "bash tools/setup_env.sh"),
    "z3": FakeToolStatus(True, "4.15.4", "", "bash tools/setup_env.sh"),
    "mypy": FakeToolStatus(True, "1.19", "", "bash tools/setup_env.sh"),
    "sage": FakeToolStatus(False, None, "sage not found on PATH", "bash tools/setup_sage.sh"),
}
STATUS = {"g0": "PASS", "g1": "PASS", "g8": "PASS", "z3": "WAIVED", "mypy": "FAIL", "selftest": "PASS"}
WAIVER = {"step": "z3", "rule": "scope_extra", "item": "python/old_gen.py", "reason": "",
          "expires": "2027-01-31", "bound_to": "0" * 64}


@dataclass
class FakeBackend:
    root: Path
    saved: list[tuple[Path, gui.Options]] = field(default_factory=lambda: list[tuple[Path, gui.Options]]())
    runs: list[gui.Options] = field(default_factory=lambda: list[gui.Options]())
    event_threads: set[int] = field(default_factory=lambda: set[int]())

    def load_registry(self) -> gui.RegistryLike:
        return FakeRegistry(STEPS)

    def tool_status(self, reg: gui.RegistryLike) -> Mapping[str, gui.ToolStatusLike]:
        return TOOLS

    def save_config(self, path: Path, opts: gui.Options) -> None:
        self.saved.append((path, opts))
        path.write_text(f"[run]\nversion = 1\nstrict_types = {'true' if opts.strict_types else 'false'}\n",
                        encoding="utf-8")

    def run(self, reg: gui.RegistryLike, opts: gui.Options, on_event: gui.EventSink,
            cancel: threading.Event) -> gui.ReportLike:
        self.runs.append(opts)
        outcomes: list[FakeOutcome] = []
        first = [s.id for s in STEPS if s.run_first and s.id in opts.steps]
        for sid in first + [x for x in opts.steps if x not in first]:
            self.event_threads.add(threading.get_ident())
            on_event({"kind": "start", "step": sid})
            on_event({"kind": "line", "step": sid, "text": f"{sid}: working"})
            cert = None
            if sid == "z3":
                on_event({"kind": "g8", "step": sid,
                          "text": "FAIL  G8: [z3] scope_extra python/gen_x.py: processed but not declared"})
                cert = self.write_cert()
            st = STATUS.get(sid, "PASS")
            on_event({"kind": "end", "step": sid, "status": st, "elapsed_s": 1.5})
            outcomes.append(FakeOutcome(sid, st, 1.5, 0 if st != "FAIL" else 1, f"{sid} summary", cert,
                                        [WAIVER] if sid == "z3" else []))
        on_event({"kind": "done"})
        return FakeReport(outcomes, 1, self.root / "report.md", self.root / "report.json",
                          opts.strict_types, [WAIVER] if "z3" in opts.steps else [])

    def write_cert(self) -> Path:
        step = {"id": "z3", "pin": "4.15.4", "scope": {"paths": ["python/gen_x.py"], "families": ["farkas"]}}
        result = {"tool": "z3", "version": "4.15.4", "command": ["z3", "--check"],
                  "scope_actual": {"files": {"python/gen_x.py": "a" * 64}, "families": ["farkas", "inverse"]},
                  "coverage": {"checked": 1, "in_scope": 1}, "result": {"pass": 1, "fail": 0}}
        cert = toolcert.build(step, result, interpreter="venv", gil_off=True, waivers=[WAIVER])
        p = self.root / "z3.toolcert.json"
        toolcert.write(p, cert)
        return p

    def violations(self, outcome: gui.OutcomeLike) -> list[gui.Violation]:
        if outcome.step != "z3":
            return []
        return [gui.Violation("z3", "scope_extra", "python/gen_x.py", "processed but not declared (scope creep)"),
                gui.Violation("z3", "scope_extra", "inverse", "family processed but not declared",
                              "families:inverse"),
                gui.Violation("z3", "sha256", "toolcert.json", "certificate sha256 does not match (tampered)"),
                gui.Violation("z3", "scope_extra", "python/old_gen.py", "processed but not declared")]


# ------------------------------------------------------------------ the main-thread guard

class GuardedTk:
    """Stands in for the Tcl interpreter object: records the thread of every call, refuses other threads."""

    def __init__(self, real: object, main: int) -> None:
        self.real = real
        self._main = main
        self.calls = 0
        self.off_thread: list[str] = []

    def __getattr__(self, name: str) -> object:
        attr: object = getattr(self.real, name)
        if not callable(attr):
            return attr
        fn: Callable[..., object] = attr

        def checked(*args: object, **kw: object) -> object:
            self.calls += 1
            if threading.get_ident() != self._main:
                self.off_thread.append(f"{name}{args[:3]!r} from thread {threading.current_thread().name}")
                raise RuntimeError(f"Tk call {name} from a non-main thread")
            return fn(*args, **kw)
        return checked


def assert_main_thread_only(g: GuardedTk) -> None:
    assert g.calls > 0, "the guard saw no Tk calls at all: it is not wired in"
    assert not g.off_thread, f"widget calls from a non-main thread: {g.off_thread}"


class PlantedApp(gui.App):
    """Planted fault: updates widgets straight from the runner's callback (the worker thread)."""

    def on_event(self, ev: Mapping[str, object]) -> None:
        sid = ev.get("step")
        if isinstance(sid, str) and sid in self.rows:
            self.rows[sid].status.configure(text=str(ev.get("kind")))
        self.status_var.set(f"event {ev.get('kind')}")


# ------------------------------------------------------------------ fixtures and helpers

@pytest.fixture
def root_dir(tmp_path: Path) -> Path:
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "gen_x.py").write_text("X = 1\n", encoding="utf-8")
    return tmp_path


_DISPLAY_PROBE_S = 20.0
_display_answered: bool | None = None


def _probe_display() -> None:
    """Open and close a hidden Tk window in a child process first. A display that refuses the connection raises
    TclError in tk.Tk() below and the test skips, as before. A display that accepts the connection and then
    never answers would block tk.Tk() in this process forever; the child is killed after 20 s instead and the
    test FAILS (never skips): the window was not tested. Probed once per session."""
    global _display_answered
    if _display_answered is None:
        code = "import tkinter\nr = tkinter.Tk()\nr.withdraw()\nr.update()\nr.destroy()\n"
        try:
            subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=_DISPLAY_PROBE_S, check=False)
            _display_answered = True
        except subprocess.TimeoutExpired:
            _display_answered = False
    if not _display_answered:
        pytest.fail(f"display did not answer within {_DISPLAY_PROBE_S:.0f} s", pytrace=False)


@pytest.fixture
def guard() -> Iterator[tuple[tk.Tk, GuardedTk]]:
    """The Tk root of one test, kept off the screen. There the real mouse pointer would reach it, and the side panel
    follows the pointer: the run test failed when its window happened to open with another step's row under the
    pointer (22 December 2026). A dialog is transient to this root and stays hidden with it."""
    _probe_display()
    try:
        master = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"no display for Tk: {e}")
    master.withdraw()   # before the first update(), which would show it, and before the guard counts calls
    g = GuardedTk(master.tk, threading.get_ident())
    setattr(master, "tk", g)  # every widget built after this copies master.tk
    yield master, g
    setattr(master, "tk", g.real)
    master.destroy()


def pump(master: tk.Tk, until: Callable[[], bool], timeout: float = 15.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        master.update()
        if until():
            master.update()
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for the window")


def make_app(master: tk.Tk, backend: FakeBackend, planted: bool = False) -> gui.App:
    return (PlantedApp if planted else gui.App)(master, backend)


def run_all(master: tk.Tk, app: gui.App) -> None:
    app.select_all()
    app.start_run()
    pump(master, lambda: app.report is not None or "error" in app.status_var.get())


def text_of(w: tk.Text) -> str:
    return w.get("1.0", "end")


# ------------------------------------------------------------------ tests

def test_window_lists_steps_greys_missing_tools(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    master.update()
    assert set(app.rows) == {s.id for s in STEPS}
    sage = app.rows["sage_homology"]
    assert sage.check.instate(["disabled"])
    assert sage.missing == [("sage", "sage not found on PATH", "bash tools/setup_sage.sh")]
    app.show_step("sage_homology")
    side = text_of(app.side_text)
    assert "sage not found on PATH" in side and "bash tools/setup_sage.sh" in side
    app.select_all()
    assert app.options().steps == ("g1", "g0", "g8", "z3", "mypy", "selftest")
    assert not sage.var.get()
    est = app.estimate_var.get()   # 5 + 40 + 2 + 30 + 60 + 10 s; longest step 60 s > 147 / 4 jobs
    assert est == "6 selected; estimated total 2 min 27 s of work, about 1 min with 4 job(s)", est
    assert "[runs first]" in str(app.rows["g0"].check.cget("text"))
    app.show_step("g0")
    assert "Runs first" in text_of(app.side_text)
    app.select_none()
    assert app.options().steps == () and "0 selected" in app.estimate_var.get()
    assert_main_thread_only(g)


def test_run_updates_statuses_and_shows_report(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    backend = FakeBackend(root_dir)
    app = make_app(master, backend, planted=PLANT)
    app.show_step("z3")
    run_all(master, app)
    assert "G8 findings:" in text_of(app.side_text) and "z3: working" in text_of(app.side_text)
    assert backend.event_threads and threading.get_ident() not in backend.event_threads, \
        "the fake runner must call on_event from the worker thread, else the test proves nothing"
    assert_main_thread_only(g)
    assert app.report is not None
    for sid, st in STATUS.items():
        assert str(app.rows[sid].status.cget("text")).startswith(st), sid
    assert app.rows["z3"].g8 and "scope_extra" in app.rows["z3"].g8[0]
    head = text_of(app.bottom_text).splitlines()
    assert head[0] == "A step failed."
    assert any("WAIVED" in h and "1 violation" in h for h in head[:3])
    waiver_rows = [h for h in head if h.startswith("WAIVED  z3")]
    assert waiver_rows and "reason: no reason given" in waiver_rows[0] and "expires 2027-01-31" in waiver_rows[0]
    assert head.index(waiver_rows[0]) < 10
    assert "Type checking: strict" in "\n".join(head)
    assert [o.step for o in app.report.outcomes][:2] == ["g0", "g1"]   # executed g0 first
    assert list(app.tree.get_children()) == ["g0", "g1", "g8", "z3", "mypy", "selftest"]  # report: run order
    assert app.group_order["Proof checks"] == ["g1", "g0", "g8"]   # the list never moves
    assert app.tree.set("mypy", "status") == "FAIL"
    app.tree.selection_set("z3")
    master.update()
    detail = text_of(app.detail_text)
    assert "Declared scope:" in detail and "Actual scope" in detail and "Coverage: checked = 1, in_scope = 1" in detail
    assert "inverse" in detail and "farkas" in detail
    assert app.current_tab() == str(app.report_tab)
    assert_main_thread_only(g)


def test_no_window_is_on_the_screen(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    """Neither the main window after a full run nor an open dialog is where the real pointer reaches it (`guard`)."""
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    run_all(master, app)
    d = _open(master, app, ("z3", "scope_extra", "python/gen_x.py"))
    assert [str(w) for w in (master, d.top) if w.winfo_ismapped()] == []
    assert_main_thread_only(g)


def test_side_panel_follows_the_pointer(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    """The pointer on any part of a row shows that row's step. The events come from Tk: `guard` keeps real ones out."""
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    row = app.rows["mypy"]
    for part in (row.check, row.status, row.check.master):   # the check button, the status, the row around them
        app.show_step("g0")
        part.event_generate("<Enter>")
        assert "Follows the strict type checking option: strict" in text_of(app.side_text), str(part)
    assert_main_thread_only(g)


def test_override_buttons_only_on_overridable_rules(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    run_all(master, app)
    app.tree.selection_set("z3")
    master.update()
    keys = set(app.violation_buttons)
    assert ("z3", "scope_extra", "python/gen_x.py") in keys
    assert ("z3", "scope_extra", "inverse") in keys
    assert ("z3", "sha256", "toolcert.json") not in keys          # non-overridable: no button
    assert ("z3", "scope_extra", "python/old_gen.py") not in keys  # already waived: shown as WAIVED
    assert_main_thread_only(g)


def _open(master: tk.Tk, app: gui.App, key: tuple[str, str, str]) -> gui.OverrideDialog:
    app.tree.selection_set("z3")
    master.update()
    app.violation_buttons[key].invoke()
    master.update()
    assert app.dialog is not None
    return app.dialog


def test_override_dialog_with_reason(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    run_all(master, app)
    d = _open(master, app, ("z3", "scope_extra", "python/gen_x.py"))
    assert d.days.get() == "30"
    d.reason.insert("1.0", "generated file the tool cannot parse")
    d.days.set("45")
    d.ok_button.invoke()
    master.update()
    assert d.written is not None and d.written["event"] == "created"
    entries, bad = overrides.load(root_dir / "overrides.toml")
    assert bad == [] and len(entries) == 1
    o = entries[0]
    assert (o.step, o.rule, o.item) == ("z3", "scope_extra", "python/gen_x.py")
    assert o.reason == "generated file the tool cannot parse"
    assert (o.expires - o.date).days == 45 and o.date == dt.date.today()
    assert o.bound_to == overrides.item_digest(root_dir, "python/gen_x.py")
    lines, probs = gui.history(root_dir)   # read_log + verify_chain
    assert probs == []
    assert [x["event"] for x in lines] == ["created"] and lines[0]["reason"] == o.reason
    assert len(app.history_tree.get_children()) == 1
    assert app.chain_var.get().startswith("Hash chain intact: 1 line")
    assert_main_thread_only(g)


def test_override_dialog_without_reason_and_limits(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    run_all(master, app)
    d = _open(master, app, ("z3", "scope_extra", "inverse"))
    d.days.set("120")
    assert d.submit() is False and "at most 90" in d.error.get().replace("1 to 90", "at most 90")
    assert not (root_dir / "overrides.toml").exists()
    d.days.set("30")
    assert d.submit() is True
    entries, bad = overrides.load(root_dir / "overrides.toml")
    assert bad == [] and entries[0].reason == overrides.NO_REASON
    assert 'reason = ""' in (root_dir / "overrides.toml").read_text(encoding="utf-8")
    assert entries[0].bound_to == overrides.item_digest(root_dir, "inverse", value="families:inverse")
    lines, _ = gui.history(root_dir)
    assert lines[-1]["event"] == "created" and lines[-1]["reason"] == overrides.NO_REASON
    # the same violation again: refused as a duplicate, nothing appended
    d2 = _open(master, app, ("z3", "scope_extra", "inverse"))
    assert d2.submit() is False and "already exists" in d2.error.get()
    assert len(gui.history(root_dir)[0]) == 1
    # a broken chain shows in the history tab
    p = overrides.log_path(root_dir)
    p.write_text(p.read_text(encoding="utf-8").replace("inverse", "inverse2"), encoding="utf-8")
    app.refresh_history()
    assert app.chain_var.get().startswith("Hash chain BROKEN")
    assert_main_thread_only(g)


def test_make_override_refuses_non_overridable(root_dir: Path) -> None:
    v = gui.Violation("z3", "sha256", "python/gen_x.py", "tampered")
    with pytest.raises(overrides.OverrideError, match="cannot be overridden"):
        gui.make_override(v, root_dir, "", 30)


def test_strict_toggle_saved_to_ci_config(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    backend = FakeBackend(root_dir)
    app = make_app(master, backend)
    assert app.strict_var.get() is True
    app.select_all()
    app.options_menu.invoke(0)   # the "Strict type checking (mypy, Pyright)" checkbutton
    assert app.strict_var.get() is False
    path = app.save_ci_config()
    assert path is not None and path == root_dir / "custodiet.toml"
    assert backend.saved[-1][1].strict_types is False
    assert "strict_types = false" in path.read_text(encoding="utf-8")
    app.options_menu.invoke(0)
    app.jobs_var.set(7)
    app.save_ci_config()
    assert backend.saved[-1][1] == gui.Options(("g1", "g0", "g8", "z3", "mypy", "selftest"), 7, True)
    assert_main_thread_only(g)


def _gnum(sid: str) -> int:
    return int(sid[1:])


def test_proof_checks_listed_in_number_order(guard: tuple[tk.Tk, GuardedTk]) -> None:
    """The Proof checks group lists G0, G1, ..., G8 in number order (steps.toml order), whatever
    order they run in; the window order is the registry order in every group."""
    runner = pytest.importorskip("custodes_cert.runner")
    master, g = guard
    reg = runner.load_registry(REPO)
    app = gui.App(master, gui.RunnerBackend(REPO))
    master.update()
    proof = app.group_order["Proof checks"]
    # The group also holds non-gate proof checks (sandboxbuild, v0.1.8 step 6); the gates among them
    # must still appear G0 to G8 in number order.
    gates = [x for x in proof if x[0] == "g" and x[1:].isdigit()]
    assert gates, proof
    assert gates == sorted(gates, key=_gnum), proof
    assert gates[0] == "g0" and gates[-1] == "g8", gates
    for grp, ids in app.group_order.items():
        assert ids == [s.id for s in reg.steps if s.group == grp], grp
    # the widgets themselves are packed in that order
    box = app.rows["g1"].check.master.master   # check -> row frame -> group box
    assert box is not None
    packed = [str(w) for w in box.winfo_children()]
    assert packed == [str(app.rows[x].check.master) for x in proof]
    assert_main_thread_only(g)


def test_real_runner_save_config_strict(root_dir: Path) -> None:
    runner = pytest.importorskip("custodes_cert.runner")
    backend = gui.RunnerBackend(REPO)
    p = root_dir / "custodiet.toml"
    backend.save_config(p, gui.Options(("g1",), 3, False))
    reg = runner.load_registry(REPO)
    cfg = runner.load_config(p, reg)
    assert cfg.strict_types is False and cfg.jobs == 3 and cfg.steps == ["g1"]
    backend.save_config(p, gui.Options(("g1",), 3, True))
    assert runner.load_config(p, reg).strict_types is True


def test_real_runner_registry_in_window(guard: tuple[tk.Tk, GuardedTk]) -> None:
    """Integration: the window built on the real runner and the real steps.toml (no run)."""
    runner = pytest.importorskip("custodes_cert.runner")
    master, g = guard
    reg = runner.load_registry(REPO)
    app = gui.App(master, gui.RunnerBackend(REPO))
    master.update()
    assert list(app.rows) == [s.id for s in reg.steps if s.group in gui.GROUPS] + \
        [s.id for s in reg.steps if s.group not in gui.GROUPS] or set(app.rows) == {s.id for s in reg.steps}
    status = runner.tool_status(reg, REPO)
    for sid, row in app.rows.items():
        want_missing = [t for t in row.step.needs if not status[t].available] if all(
            t in status for t in row.step.needs) else row.missing
        assert [m[0] for m in row.missing] == want_missing, sid
        assert row.check.instate(["disabled"]) == bool(row.missing), sid
    app.select_all()
    assert set(app.options().steps) == {sid for sid, r in app.rows.items() if not r.missing}
    assert_main_thread_only(g)


def test_real_runner_one_step_through_window(guard: tuple[tk.Tk, GuardedTk], tmp_path: Path) -> None:
    """Integration: Run one step (g1) through the window and the real runner, in a worker thread, with the report
    written to a temporary directory. The checkout is a throwaway one with its own steps.toml and no
    keys/allowed_signers, so the run is never signed with this machine's key and nothing is written into the
    checkout under test (it once signed a g1 run of this checkout with the real battery key and left
    .custodiet/receipt.json in it)."""
    pytest.importorskip("custodes_cert.runner")
    root = tmp_path / "co"
    root.mkdir()
    (root / "steps.toml").write_text(
        'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
        'setup = "bash tools/setup_env.sh"\n\n[[step]]\nid = "g1"\ngroup = "Proof checks"\n'
        'title = "G1: forbidden tokens"\ndescription = "test step g1"\n'
        'command = ["{python}", "-c", "print(\'G1 PASS\')"]\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n',
        encoding="utf-8")
    master, g = guard
    app = gui.App(master, gui.RunnerBackend(root, report_dir=tmp_path / "report"))
    app.select_none()
    app.rows["g1"].var.set(True)
    app.start_run()
    pump(master, lambda: app.report is not None or "error" in app.status_var.get(), timeout=120)
    assert app.report is not None, app.status_var.get()
    assert [(o.step, o.status) for o in app.report.outcomes] == [("g1", "PASS")]
    assert str(app.rows["g1"].status.cget("text")).startswith("PASS")
    assert app.report.report_md.is_file() and app.report.report_json.is_file()
    head = text_of(app.bottom_text)
    assert "G0 was not run" in head and "Type checking: strict" in head
    assert app.tree.set("g1", "status") == "PASS"
    assert not (root / ".custodiet").exists()   # an unsigned checkout: no receipt anywhere
    assert_main_thread_only(g)


def test_save_failure_is_reported_not_raised(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir))
    assert app.save_ci_config(root_dir / "no_such_dir" / "custodiet.toml") is None
    assert app.status_var.get().startswith("Could not save")
    assert_main_thread_only(g)


def test_planted_widget_call_from_worker_is_detected(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, g = guard
    app = make_app(master, FakeBackend(root_dir), planted=True)
    run_all(master, app)
    with pytest.raises(AssertionError, match="non-main thread"):
        assert_main_thread_only(g)
    assert any("custodiet-runner" in x for x in g.off_thread)


def test_parse_g8_line() -> None:
    v = gui.parse_g8_line("FAIL  G8: [z3] scope_extra python/gen_x.py: processed but not declared (scope creep)")
    assert v == gui.Violation("z3", "scope_extra", "python/gen_x.py", "processed but not declared (scope creep)")
    v2 = gui.parse_g8_line("[z3] sha256 toolcert.json: tampered; override refused: rule sha256 cannot be overridden")
    assert v2 is not None and v2.msg == "tampered" and not v2.overridable
    assert gui.parse_g8_line("NOTE  G8: z3: tool z3") is None


# ------------------------------------------------------------------ App's hints resolve before load_tk

# Run in a fresh Python (the claw reaches it through the conftest's sitecustomize): gui's `tk` is not bound yet,
# and beartype has cached no forward reference. load_tk is wrapped to stop the constructor right after it runs,
# so no display is needed; the master is a tkinter.Tk made without its __init__ (no Tcl interpreter).
_FIRST_APP = """\
import sys, tkinter
from pathlib import Path
from custodes_cert import gui
assert "tk" not in vars(gui), "gui bound tk at import"
class Stop(Exception):
    pass
real = gui.load_tk
def load_tk():
    real()
    raise Stop
gui.load_tk = load_tk
try:
    gui.App(tkinter.Tk.__new__(tkinter.Tk), gui.RunnerBackend(Path(sys.argv[1])))
except Stop:
    print("REACHED_BODY", gui.tk is tkinter)
"""
_FIXED_HINT = "def __init__(self, master: tkinter.Tk, backend: Backend) -> None:"
_SABOTAGED_HINT = "def __init__(self, master: tk.Tk, backend: Backend) -> None:"
_CLAW_ON = os.environ.get("CUSTODES_BEARTYPE_CLAW", "1") != "0"
_PKG = Path(gui.__file__).resolve().parent   # the custodes_cert imported here (the checkout, or a staged copy)


def _first_app(py_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(py_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-c", _FIRST_APP, str(REPO)], capture_output=True, text=True,
                          timeout=120, check=False, env=env)


def test_app_hint_resolves_before_load_tk() -> None:
    """The first App() in a process passes beartype's argument check (v0.1.8.2: `master: tk.Tk` named this
    module's alias tk, which beartype resolved as a module "tk" that does not exist, so every window test failed
    under the claw). The window tests check the other tkinter hints, past load_tk."""
    r = _first_app(_PKG.parent)
    assert r.returncode == 0 and "REACHED_BODY True" in r.stdout, r.stdout + r.stderr


def test_app_hint_sabotage_is_caught(tmp_path: Path) -> None:
    """Planted fault: a copy of the package with the old hint `master: tk.Tk` must fail the same check, under the
    claw, with beartype's unresolvable forward reference. Without the claw nothing checks hints: skipped."""
    if not _CLAW_ON:
        pytest.skip("beartype claw off: hints are not checked")
    pkg = tmp_path / "py" / "custodes_cert"
    shutil.copytree(_PKG, pkg, ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    src = (pkg / "gui.py").read_text(encoding="utf-8")
    assert src.count(_FIXED_HINT) == 1, "the App.__init__ hint moved: update this planted fault"
    (pkg / "gui.py").write_text(src.replace(_FIXED_HINT, _SABOTAGED_HINT), encoding="utf-8")
    r = _first_app(tmp_path / "py")
    assert r.returncode != 0 and "REACHED_BODY" not in r.stdout, r.stdout + r.stderr
    assert "BeartypeCallHintPep484ForwardRefStrException" in r.stderr, r.stderr


# ------------------------------------------------------------------ screenshots (opt-in)

class _XImage(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("xoffset", ctypes.c_int),
                ("format", ctypes.c_int), ("data", ctypes.c_void_p), ("byte_order", ctypes.c_int),
                ("bitmap_unit", ctypes.c_int), ("bitmap_bit_order", ctypes.c_int),
                ("bitmap_pad", ctypes.c_int), ("depth", ctypes.c_int), ("bytes_per_line", ctypes.c_int),
                ("bits_per_pixel", ctypes.c_int)]


def screenshot(master: tk.Tk, path: Path) -> tuple[int, int]:
    """Grab the window (with its frame and menu) through Xlib and write a PNG with the stdlib."""
    master.update()
    lib = ctypes.util.find_library("X11")
    assert lib is not None
    x = ctypes.cdll.LoadLibrary(lib)
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XGetImage.restype = ctypes.POINTER(_XImage)
    x.XGetImage.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
                            ctypes.c_uint, ctypes.c_ulong, ctypes.c_int]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    u = ctypes.c_uint
    x.XGetGeometry.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(u), ctypes.POINTER(u), ctypes.POINTER(u), ctypes.POINTER(u)]
    disp = x.XOpenDisplay(None)
    assert disp
    try:
        wid = int(master.wm_frame(), 16)
        rt, gx, gy = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int()
        gw, gh, gb, gd = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        assert x.XGetGeometry(disp, wid, ctypes.byref(rt), ctypes.byref(gx), ctypes.byref(gy), ctypes.byref(gw),
                              ctypes.byref(gh), ctypes.byref(gb), ctypes.byref(gd))
        w, h = gw.value, gh.value   # the whole frame window, decorations and menu included
        img = x.XGetImage(disp, wid, 0, 0, w, h, 0xFFFFFFFF, 2).contents   # ZPixmap
        assert img.bits_per_pixel == 32, img.bits_per_pixel
        raw = ctypes.string_at(img.data, img.bytes_per_line * img.height)
        rows: list[bytes] = []
        for yy in range(img.height):
            line = raw[yy * img.bytes_per_line: yy * img.bytes_per_line + 4 * img.width]
            rgb = bytearray(3 * img.width)
            rgb[0::3], rgb[1::3], rgb[2::3] = line[2::4], line[1::4], line[0::4]
            rows.append(b"\x00" + bytes(rgb))
        size = (img.width, img.height)
    finally:
        x.XCloseDisplay(disp)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size[0], size[1], 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)
    return size


@pytest.mark.skipif(not os.environ.get("CUSTODES_GUI_SHOTS"), reason="set CUSTODES_GUI_SHOTS=<dir> to write")
def test_screenshots(guard: tuple[tk.Tk, GuardedTk], root_dir: Path) -> None:
    master, _g = guard
    out = Path(os.environ["CUSTODES_GUI_SHOTS"])
    out.mkdir(parents=True, exist_ok=True)
    app = make_app(master, FakeBackend(root_dir))
    master.geometry("1100x720+40+40")
    app.select_all()
    master.deiconify()   # the only test whose window is on the screen: the pictures are taken from there
    pump(master, lambda: master.winfo_ismapped() == 1)
    time.sleep(0.5)
    master.update()
    app.show_step("sage_homology")   # only now: a window that opens under the pointer shows the step below it
    screenshot(master, out / "gui_main.png")
    app.start_run()
    pump(master, lambda: app.report is not None)
    app.tree.selection_set("z3")
    time.sleep(0.5)
    master.update()
    screenshot(master, out / "gui_report.png")
    assert (out / "gui_main.png").stat().st_size > 1000 and (out / "gui_report.png").stat().st_size > 1000

