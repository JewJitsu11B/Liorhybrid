"""The custodiet desktop window (docs/plans/TOOLS_AND_RUNNER_PLAN.md section 3).

Run it with `python -m custodes_cert.gui [--root DIR]` (or `custodiet gui`). It needs a checkout or a
workspace (`custodiet workspace init DIR`, v0.1.8.2): the steps come from steps.toml through
custodes_cert.runner (docs/plans/RUNNER_API.md).

Threading rule: the runner runs in one worker thread. Its `on_event` callback only puts the event into a
queue.Queue; the Tk thread drains that queue with `after()`. No widget is touched from any other thread.

This is the only module of the package that imports tkinter; CI mode (custodes_cert.runner --ci) never
imports it. Since v0.1.8.2 (item 2) not even this module imports it at the top: main() and App load it (load_tk),
so `import custodes_cert.gui` works in a Python without Tk, and `custodiet gui` there prints one line naming the
package to install and exits 2, with no traceback."""
from __future__ import annotations

import argparse
import datetime as _dt
import getpass
import importlib
import json
import queue
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import (TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable,
                    Tuple, Union, cast)

from . import overrides

# Parameter and return hints name tkinter.X and tkinter.ttk.X, never tk.X or ttk.X (v0.1.8.2 beartype fix).
# Under the claw, beartype resolves a dotted string hint it cannot evaluate at decoration time as an absolute
# module path: "tk.Tk" became module "tk", which does not exist (tk is only this module's alias, bound by
# load_tk), so every App() failed its argument check. "tkinter.Tk" resolves by importing tkinter, which any
# caller holding a Tk root has done. Annotated variables inside a body are the opposite: the claw evaluates
# them as expressions there, where only the names load_tk bound exist, so they keep tk.X and ttk.X.
if TYPE_CHECKING:   # the type checkers see the modules; at run time load_tk binds them
    import tkinter
    import tkinter.ttk
    import tkinter as tk
    from tkinter import ttk

# The one line `custodiet gui` prints when this Python has no Tk (exit 2). Debian and Ubuntu ship Tk for the system
# Python as the package python3-tk; other Pythons bring it with their installer.
NO_TK = ("custodiet gui: this Python has no Tk (tkinter cannot be imported: {why}); install Tk for it, on Debian "
         "and Ubuntu the package python3-tk (sudo apt-get install python3-tk)")


class NoTk(Exception):
    """Tk cannot be loaded in this Python; str() is the one line to print."""


def load_tk() -> None:
    """Import tkinter and tkinter.ttk and bind them as this module's `tk` and `ttk`. Raises NoTk when they cannot
    be imported (no tkinter module, or its _tkinter extension without the Tk library)."""
    try:
        tk_mod = importlib.import_module("tkinter")
        ttk_mod = importlib.import_module("tkinter.ttk")
    except ImportError as e:
        raise NoTk(NO_TK.format(why=f"{type(e).__name__}: {e}")) from None
    globals()["tk"] = tk_mod
    globals()["ttk"] = ttk_mod

GROUPS = ("Proof checks", "Re-checks", "Independent systems", "Code quality", "Self-tests")
MAX_JOBS = 12
DEFAULT_EXPIRY_DAYS = 30
POLL_MS = 50

COLORS = {"PASS": "#1a7f37", "FAIL": "#cf222e", "ERROR": "#cf222e", "SKIP": "#6e7781",
           "WAIVED": "#9a6700", "running": "#0969da", "queued": "#6e7781", "": "#000000"}

BOTTOM_LINES = {0: "All selected steps passed.",
                1: "A step failed.",
                2: "Setup or configuration error: the run could not be completed.",
                3: "Passed, but something was skipped (skipped is never passed).",
                4: "Passed only with waivers (a waiver is not a pass).",
                5: "Passed with reused verdicts: a step was reused rather than run (REUSED is never PASS)."}


# ------------------------------------------------------------------ the runner interface the GUI uses
# Structural types matching docs/plans/RUNNER_API.md, so the real runner and a test fake both fit.

@runtime_checkable
class StepLike(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def group(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def needs(self) -> Sequence[str]: ...
    @property
    def est_s(self) -> int: ...
    @property
    def strict(self) -> bool: ...


@runtime_checkable
class RegistryLike(Protocol):
    @property
    def steps(self) -> Sequence[StepLike]: ...


@runtime_checkable
class ToolStatusLike(Protocol):
    @property
    def available(self) -> bool: ...
    @property
    def version(self) -> Optional[str]: ...
    @property
    def reason(self) -> str: ...
    @property
    def setup(self) -> str: ...


@runtime_checkable
class OutcomeLike(Protocol):
    @property
    def step(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def elapsed_s(self) -> float: ...
    @property
    def exit_code(self) -> Optional[int]: ...
    @property
    def summary(self) -> str: ...
    @property
    def toolcert(self) -> Optional[Path]: ...
    @property
    def waivers(self) -> Sequence[Mapping[str, str]]: ...


@runtime_checkable
class ReportLike(Protocol):
    @property
    def outcomes(self) -> Sequence[OutcomeLike]: ...
    @property
    def exit_code(self) -> int: ...
    @property
    def report_md(self) -> Path: ...
    @property
    def report_json(self) -> Path: ...
    @property
    def strict_types(self) -> bool: ...
    @property
    def waivers(self) -> Sequence[Mapping[str, str]]: ...


EventSink = Callable[[Mapping[str, object]], None]


@dataclass(frozen=True)
class Options:
    """What the window lets the user choose; the backend turns it into a runner.RunConfig."""
    steps: Tuple[str, ...]
    jobs: int
    strict_types: bool


@dataclass(frozen=True)
class Violation:
    """One G8 violation of one tool step. `value` is what an override's bound_to hashes for a non-file
    item (a family, a version, the coverage numbers); None means the item is a file under the root."""
    step: str
    rule: str
    item: str
    msg: str
    value: Optional[str] = None

    @property
    def overridable(self) -> bool:
        return self.rule in overrides.OVERRIDABLE


@runtime_checkable
class Backend(Protocol):
    @property
    def root(self) -> Path: ...
    def load_registry(self) -> RegistryLike: ...
    def tool_status(self, reg: RegistryLike) -> Mapping[str, ToolStatusLike]: ...
    def save_config(self, path: Path, opts: Options) -> None: ...
    def run(self, reg: RegistryLike, opts: Options, on_event: EventSink,
            cancel: threading.Event) -> ReportLike: ...
    def violations(self, outcome: OutcomeLike) -> List[Violation]: ...


# ------------------------------------------------------------------ pure helpers (no Tk)

_G8_LINE = re.compile(r"\[(?P<step>[^\]]+)\] (?P<rule>\S+) (?P<item>.+?): (?P<msg>.*)$")


def parse_g8_line(text: str) -> Optional[Violation]:
    """A G8 finding line (`FAIL  G8: [step] rule item: msg`, or the bare `[step] rule item: msg`)."""
    body = text.split("G8:", 1)[1].strip() if "G8:" in text else text.strip()
    m = _G8_LINE.match(body)
    if m is None:
        return None
    msg = m.group("msg").split("; override refused:", 1)[0]
    return Violation(m.group("step"), m.group("rule"), m.group("item"), msg)


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    m, r = divmod(s, 60)
    if m < 60:
        return f"{m} min {r} s" if r else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def runs_first(step: StepLike) -> bool:
    """Step.run_first (RUNNER_API.md): executed before the other selected steps. The GUI only notes it;
    it never moves the step in the list. Read with a default so a registry without the key still works."""
    return getattr(step, "run_first", False) is True


def missing_tools(step: StepLike, status: Mapping[str, ToolStatusLike]) -> List[Tuple[str, str, str]]:
    """(tool, reason, setup command) for every tool the step needs that is not available."""
    out: List[Tuple[str, str, str]] = []
    for t in step.needs:
        st = status.get(t)
        if st is None:
            out.append((t, "tool is not in the registry", "bash tools/setup_env.sh"))
        elif not st.available:
            out.append((t, st.reason or "not found", st.setup))
    return out


def waiver_line(w: Mapping[str, str]) -> str:
    reason = (w.get("reason") or "").strip() or overrides.NO_REASON
    return (f"WAIVED  {w.get('step', '?')}  {w.get('rule', '?')}  {w.get('item', '?')}"
            f"  | reason: {reason}  | expires {w.get('expires', '?')}")


def bottom_line(rep: ReportLike, selected: Sequence[str]) -> List[str]:
    lines = [BOTTOM_LINES.get(rep.exit_code, f"Runner exit code {rep.exit_code}.")]
    if rep.waivers:
        lines.append(f"{len(rep.waivers)} violation(s) WAIVED by manual override (waived, not passed).")
    lines.append("Type checking: strict (the release standard)." if rep.strict_types else
                 "Type checking: default mode. This run is weaker than the release standard.")
    if "g0" not in selected:
        lines.append("G0 was not run: the gates themselves were not tested in this run.")
    return lines


def as_dict(x: object) -> Optional[Dict[str, object]]:
    """A JSON object (or any dict) with its keys as strings; None if `x` is not a dict."""
    if not isinstance(x, dict):
        return None
    d = cast("Dict[object, object]", x)   # proven a dict just above; its key and value types are open
    return {str(k): v for k, v in d.items()}


def as_list(x: object) -> Optional[List[object]]:
    if not isinstance(x, list):
        return None
    return list(cast("List[object]", x))   # proven a list just above


def canonical(obj: object) -> str:
    """The same canonical JSON as custodes_cert.schema.canonical (what G8 hashes)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def receipt_lines(root: Path, report_json: Path) -> List[str]:
    """The run receipt of a report, verified before the verdicts are shown (v0.1.8 step 4). Empty when the
    checkout has no keys/allowed_signers (signing not enabled). A release receipt must also be signed by the
    release key pinned outside the checkout (runner.accept_receipt: A4 and the release pin)."""
    from . import runner, sign
    if not sign.enabled(root):
        return []
    rp = report_json.parent / "receipt.json"
    if not rp.is_file():
        return ["RECEIPT MISSING: this checkout signs its runs, but this report has no receipt.json; "
                "do not trust the verdicts below."]
    probs = runner.accept_receipt(report_json.parent, root)
    if probs:
        return ["RECEIPT DOES NOT HOLD; do not trust the verdicts below:"] + [f"  {p}" for p in probs]
    return ["Receipt verified: report.json and receipt.json are signed and speak for this checkout's tree."]


def toolcert_summary(path: Path) -> List[str]:
    """Declared scope, actual scope and coverage of one tool run certificate, as plain text lines."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"Run certificate {path}: cannot be read ({e})"]
    cert = as_dict(raw)
    if cert is None:
        return [f"Run certificate {path}: not a JSON object"]
    out = [f"Run certificate: {path}",
           f"Tool: {cert.get('tool')} {cert.get('version')} (pin {cert.get('pin')}), "
           f"interpreter {cert.get('interpreter')}, GIL off: {cert.get('gil_off')}"]
    out.append("Declared scope:")
    out += _scope_lines(cert.get("scope_declared"))
    out.append("Actual scope (from the tool's own output):")
    out += _scope_lines(cert.get("scope_actual"))
    cov = as_dict(cert.get("coverage"))
    if cov is not None:
        parts = [f"{k} = {v}" for k, v in sorted(cov.items())]
        out.append("Coverage: " + (", ".join(parts) if parts else "(none recorded)"))
    else:
        out.append("Coverage: (none recorded)")
    return out


def _scope_lines(scope: object, limit: int = 40) -> List[str]:
    sd = as_dict(scope)
    if not sd:
        return ["    (empty)"]
    out: List[str] = []
    for key, val in sorted(sd.items()):
        vd, vl = as_dict(val), as_list(val)
        if vd is not None:
            names = sorted(vd)
        elif vl is not None:
            names = [str(x) for x in vl]
        else:
            names = [str(val)]
        out.append(f"    {key} ({len(names)}):")
        out += [f"        {n}" for n in names[:limit]]
        if len(names) > limit:
            out.append(f"        ... and {len(names) - limit} more")
    return out


def make_override(v: Violation, root: Path, reason: str, days: int, *, by: Optional[str] = None,
                  today: Optional[_dt.date] = None) -> overrides.Override:
    """Validate the dialog's input through overrides.parse_entry (the same rules G8 applies)."""
    if v.rule not in overrides.OVERRIDABLE:
        raise overrides.OverrideError(f"rule {v.rule} cannot be overridden")
    if not 1 <= days <= overrides.MAX_DAYS:
        raise overrides.OverrideError(f"expiry must be 1 to {overrides.MAX_DAYS} days ahead, not {days}")
    d = today or _dt.date.today()
    bound = overrides.item_digest(root, v.item, value=v.value)
    return overrides.parse_entry({"step": v.step, "rule": v.rule, "item": v.item, "reason": reason,
                                  "by": by or getpass.getuser(), "date": d.isoformat(),
                                  "expires": (d + _dt.timedelta(days=days)).isoformat(),
                                  "bound_to": bound})


def history(root: Path) -> Tuple[List[Dict[str, object]], List[str]]:
    """The override log's lines and its problems (unreadable lines and hash-chain breaks)."""
    lines, problems = overrides.read_log(root)
    problems = list(problems) + list(overrides.verify_chain(lines))
    rows = [r for r in (as_dict(d) for d in lines) if r is not None]
    return rows, problems


# ------------------------------------------------------------------ the queue between threads

QueueItem = Union[Tuple[str, Mapping[str, object]], Tuple[str, ReportLike], Tuple[str, str]]


# ------------------------------------------------------------------ the window

class StepRow:
    def __init__(self, step: StepLike, var: tkinter.BooleanVar, check: tkinter.ttk.Checkbutton,
                 status: tkinter.ttk.Label, missing: List[Tuple[str, str, str]]) -> None:
        self.step = step
        self.var = var
        self.check = check
        self.status = status
        self.missing = missing
        self.last_line = ""
        self.g8: List[str] = []


class App:
    """The main window. `master` is the Tk root (tests pass their own)."""

    def __init__(self, master: tkinter.Tk, backend: Backend) -> None:
        load_tk()   # binds tk and ttk for every widget this window and its dialogs make
        self.master = master
        self.backend = backend
        self.events: "queue.Queue[QueueItem]" = queue.Queue()
        self.cancel_flag = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.report: Optional[ReportLike] = None
        self.last_selection: Tuple[str, ...] = ()
        self.rows: Dict[str, StepRow] = {}
        self.group_order: Dict[str, List[str]] = {}   # group -> step ids, in steps.toml order (never re-sorted)
        self.violation_buttons: Dict[Tuple[str, str, str], ttk.Button] = {}
        self.dialog: Optional[OverrideDialog] = None
        self.shown_step: Optional[str] = None   # the step in the side panel, refreshed by live events

        master.title("custodiet: run the checks")
        master.geometry("1100x720")
        self.strict_var = tk.BooleanVar(master, value=True)
        self.jobs_var = tk.IntVar(master, value=4)
        self.status_var = tk.StringVar(master, value="")
        self.estimate_var = tk.StringVar(master, value="")
        self._build_menu()

        self.notebook = ttk.Notebook(master)
        self.notebook.pack(fill="both", expand=True)
        self.steps_tab = ttk.Frame(self.notebook)
        self.report_tab = ttk.Frame(self.notebook)
        self.history_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.steps_tab, text="Steps")
        self.notebook.add(self.report_tab, text="Report")
        self.notebook.add(self.history_tab, text="Override history")
        ttk.Label(master, textvariable=self.status_var, anchor="w").pack(fill="x", side="bottom")

        self.registry = backend.load_registry()
        self.tool_status = backend.tool_status(self.registry)
        self._build_steps_tab()
        self._build_report_tab()
        self._build_history_tab()
        self.refresh_history()
        self.update_estimate()
        self.master.after(POLL_MS, self.drain)

    # -------------------------------------------------------------- menu and options

    def _build_menu(self) -> None:
        bar = tk.Menu(self.master)
        opts = tk.Menu(bar, tearoff=False)
        opts.add_checkbutton(label="Strict type checking (mypy, Pyright)", variable=self.strict_var,
                             onvalue=True, offvalue=False, command=self.update_estimate)
        jobs = tk.Menu(opts, tearoff=False)
        for n in range(1, MAX_JOBS + 1):
            jobs.add_radiobutton(label=str(n), value=n, variable=self.jobs_var, command=self.update_estimate)
        opts.add_cascade(label="Jobs", menu=jobs)
        opts.add_separator()
        opts.add_command(label="Save as CI config (custodiet.toml)", command=self.save_ci_config)
        bar.add_cascade(label="Options", menu=opts)
        self.options_menu = opts
        self.master.configure(menu=bar)

    def options(self) -> Options:
        sel = tuple(r.step.id for r in self.rows.values() if r.var.get() and not r.missing)
        jobs = max(1, min(MAX_JOBS, self.jobs_var.get()))
        return Options(sel, jobs, bool(self.strict_var.get()))

    def save_ci_config(self, path: Optional[Path] = None) -> Optional[Path]:
        """Write the selection, jobs and strict_types as a CI config. None (and the reason in the status
        bar) if the runner refused it."""
        target = path or self.backend.root / "custodiet.toml"
        try:
            self.backend.save_config(target, self.options())
        except Exception as e:  # the runner raises its own ConfigError or OSError; show it, never crash
            self.status_var.set(f"Could not save {target}: {e}")
            return None
        self.status_var.set(f"Saved CI config to {target} (strict_types = "
                            f"{'true' if self.strict_var.get() else 'false'}).")
        return target

    # -------------------------------------------------------------- steps tab

    def _build_steps_tab(self) -> None:
        body = ttk.Frame(self.steps_tab)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        canvas = tk.Canvas(left, highlightthickness=0)

        def yview(*args: str) -> None:   # the scrollbar's protocol: moveto F | scroll N units|pages
            if args and args[0] == "moveto":
                canvas.yview_moveto(float(args[1]))
            elif len(args) >= 3 and args[0] == "scroll":
                canvas.yview_scroll(int(args[1]), "pages" if args[2].startswith("page") else "units")
        scroll = ttk.Scrollbar(left, orient="vertical", command=yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.steps_canvas = canvas

        side = ttk.LabelFrame(body, text="About this step", width=380)
        side.pack(side="right", fill="y", padx=6, pady=6)
        side.pack_propagate(False)
        self.side_text = tk.Text(side, wrap="word", width=46, relief="flat", height=20)
        self.side_text.pack(fill="both", expand=True)
        self.side_text.configure(state="disabled")

        steps = list(self.registry.steps)
        groups = list(GROUPS) + sorted({s.group for s in steps} - set(GROUPS))
        for g in groups:
            members = [s for s in steps if s.group == g]   # steps.toml order; run order never moves a row
            if not members:
                continue
            self.group_order[g] = [s.id for s in members]
            box = ttk.LabelFrame(inner, text=g)
            box.pack(fill="x", padx=4, pady=4, anchor="n")
            for s in members:
                self._add_row(box, s)

        bar = ttk.Frame(self.steps_tab)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Button(bar, text="Select all", command=self.select_all).pack(side="left")
        ttk.Button(bar, text="Select none", command=self.select_none).pack(side="left", padx=4)
        ttk.Label(bar, textvariable=self.estimate_var).pack(side="left", padx=12)
        self.cancel_button = ttk.Button(bar, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right")
        self.run_button = ttk.Button(bar, text="Run", command=self.start_run)
        self.run_button.pack(side="right", padx=4)

    def _add_row(self, box: tkinter.ttk.LabelFrame, s: StepLike) -> None:
        miss = missing_tools(s, self.tool_status)
        row = ttk.Frame(box)
        row.pack(fill="x", padx=2, pady=1)
        var = tk.BooleanVar(self.master, value=False)
        text = f"{s.title}  (about {fmt_seconds(s.est_s)})" + ("  [runs first]" if runs_first(s) else "")
        check = ttk.Checkbutton(row, text=text, variable=var, command=self.update_estimate)
        check.pack(side="left")
        status = ttk.Label(row, text="", width=14, anchor="e")
        status.pack(side="right")
        if miss:
            check.state(["disabled"])
            names = ", ".join(t for t, _r, _c in miss)
            ttk.Label(row, text=f"missing: {names}", foreground=COLORS["SKIP"]).pack(side="left", padx=8)
        r = StepRow(s, var, check, status, miss)
        self.rows[s.id] = r
        for w in (row, check, status):
            w.bind("<Enter>", self._hover(s.id))

    def _hover(self, sid: str) -> Callable[["tkinter.Event[tkinter.Misc]"], None]:
        def handler(_e: "tkinter.Event[tkinter.Misc]") -> None:
            self.show_step(sid)
        return handler

    def show_step(self, sid: str) -> None:
        self.shown_step = sid
        r = self.rows[sid]
        s = r.step
        lines = [s.title, "", s.description, "",
                 f"Group: {s.group}", f"Estimated time: {fmt_seconds(s.est_s)}",
                 f"Needs: {', '.join(s.needs) if s.needs else 'nothing'}"]
        if runs_first(s):
            lines.append("Runs first: the runner executes it before every other selected step; "
                         "the list keeps the steps.toml order.")
        if s.strict:
            lines.append("Follows the strict type checking option: "
                         + ("strict" if self.strict_var.get() else "default mode (weaker)"))
        if r.missing:
            lines += ["", "Not available on this machine:"]
            for t, reason, setup in r.missing:
                lines += [f"  {t}: {reason}", f"  set it up with: {setup}"]
        if r.last_line:
            lines += ["", "Last output:", r.last_line]
        if r.g8:
            lines += ["", "G8 findings:"] + r.g8
        self.set_text(self.side_text, "\n".join(lines))

    @staticmethod
    def set_text(w: tkinter.Text, text: str) -> None:
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("1.0", text)
        w.configure(state="disabled")

    def select_all(self) -> None:
        for r in self.rows.values():
            r.var.set(not r.missing)
        self.update_estimate()

    def select_none(self) -> None:
        for r in self.rows.values():
            r.var.set(False)
        self.update_estimate()

    def update_estimate(self) -> None:
        opts = self.options()
        total = sum(self.rows[i].step.est_s for i in opts.steps)
        floor = max([self.rows[i].step.est_s for i in opts.steps] + [total / opts.jobs])
        self.estimate_var.set(f"{len(opts.steps)} selected; estimated total {fmt_seconds(total)} of work, "
                              f"about {fmt_seconds(floor)} with {opts.jobs} job(s)")

    # -------------------------------------------------------------- running

    def start_run(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        opts = self.options()
        if not opts.steps:
            self.status_var.set("Nothing selected.")
            return
        self.last_selection = opts.steps
        self.cancel_flag.clear()
        for r in self.rows.values():
            r.last_line, r.g8 = "", []
            self.set_status(r.step.id, "queued" if r.step.id in opts.steps else "")
        self.run_button.state(["disabled"])
        self.cancel_button.state(["!disabled"])
        self.status_var.set(f"Running {len(opts.steps)} step(s) with {opts.jobs} job(s), "
                            f"{'strict' if opts.strict_types else 'default'} type checking...")
        self.worker = threading.Thread(target=self._work, args=(opts,), name="custodiet-runner", daemon=True)
        self.worker.start()

    def on_event(self, ev: Mapping[str, object]) -> None:
        """Called by the runner, possibly from a worker thread: it only enqueues."""
        self.events.put(("event", ev))

    def _work(self, opts: Options) -> None:
        """Worker thread body: never touches a widget, only the queue."""
        try:
            rep = self.backend.run(self.registry, opts, self.on_event, self.cancel_flag)
        except Exception as e:  # any runner failure is reported in the window, not lost in a thread
            self.events.put(("error", f"{type(e).__name__}: {e}"))
            return
        self.events.put(("report", rep))

    def cancel(self) -> None:
        self.cancel_flag.set()
        self.status_var.set("Canceling: running steps are being stopped...")

    def drain(self) -> None:
        """Tk thread: apply every queued item, then poll again."""
        try:
            while True:
                tag, payload = self.events.get_nowait()
                if tag == "event" and isinstance(payload, Mapping):
                    self.apply_event(payload)
                    if self.shown_step is not None and payload.get("step") == self.shown_step:
                        self.show_step(self.shown_step)
                elif tag == "error" and isinstance(payload, str):
                    self.run_finished()
                    self.status_var.set(f"The run stopped with an error: {payload}")
                elif tag == "report" and not isinstance(payload, (str, Mapping)):
                    self.run_finished()
                    self.show_report(payload)
        except queue.Empty:
            pass
        self.master.after(POLL_MS, self.drain)

    def apply_event(self, ev: Mapping[str, object]) -> None:
        kind, sid = ev.get("kind"), ev.get("step")
        r = self.rows.get(sid) if isinstance(sid, str) else None
        text = ev.get("text")
        if kind == "start" and r is not None:
            self.set_status(r.step.id, "running")
        elif kind == "line" and r is not None and isinstance(text, str):
            r.last_line = text
        elif kind == "g8" and r is not None and isinstance(text, str):
            r.g8.append(text)
        elif kind == "end" and r is not None:
            st = ev.get("status")
            el = ev.get("elapsed_s")
            label = str(st) if st is not None else "?"
            if isinstance(el, (int, float)):
                label += f" {fmt_seconds(el)}"
            self.set_status(r.step.id, label)
        elif kind == "done":
            self.status_var.set("Run finished; building the report...")

    def set_status(self, sid: str, label: str) -> None:
        key = label.split(" ", 1)[0]
        self.rows[sid].status.configure(text=label, foreground=COLORS.get(key, "#000000"))

    def run_finished(self) -> None:
        self.run_button.state(["!disabled"])
        self.cancel_button.state(["disabled"])

    # -------------------------------------------------------------- report tab

    def _build_report_tab(self) -> None:
        self.bottom_text = tk.Text(self.report_tab, height=7, wrap="word", relief="flat")
        self.bottom_text.pack(fill="x", padx=6, pady=6)
        self.bottom_text.configure(state="disabled")
        cols = ("status", "time", "summary")
        self.tree = ttk.Treeview(self.report_tab, columns=cols, height=8)
        self.tree.heading("#0", text="step")
        self.tree.heading("status", text="status")
        self.tree.heading("time", text="time")
        self.tree.heading("summary", text="summary")
        self.tree.column("#0", width=180)
        self.tree.column("status", width=80)
        self.tree.column("time", width=80)
        self.tree.column("summary", width=700)
        for k, c in COLORS.items():
            if k:
                self.tree.tag_configure(k, foreground=c)
        self.tree.pack(fill="x", padx=6)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self.show_detail())
        detail = ttk.Frame(self.report_tab)
        detail.pack(fill="both", expand=True, padx=6, pady=6)
        self.detail_text = tk.Text(detail, wrap="none", height=12)
        self.detail_text.pack(side="left", fill="both", expand=True)
        self.detail_text.configure(state="disabled")
        self.violations_frame = ttk.LabelFrame(detail, text="G8 violations", width=480)
        self.violations_frame.pack(side="right", fill="y", padx=(6, 0))
        self.violations_frame.pack_propagate(False)

    def show_report(self, rep: ReportLike) -> None:
        self.report = rep
        head = bottom_line(rep, self.last_selection)
        if rep.waivers:
            head += ["", "Waivers (listed first; each is a violation that was overridden by hand):"]
            head += [waiver_line(w) for w in rep.waivers]
        root = getattr(self.backend, "root", None)
        if isinstance(root, Path):
            head = receipt_lines(root, Path(rep.report_json)) + head
        head += ["", f"Reports: {rep.report_md}  and  {rep.report_json}"]
        self.set_text(self.bottom_text, "\n".join(head))
        self.tree.delete(*self.tree.get_children())
        for o in rep.outcomes:
            self.tree.insert("", "end", iid=o.step, text=o.step, tags=(o.status,),
                             values=(o.status, fmt_seconds(o.elapsed_s), o.summary.replace("\n", " ")))
            if o.step in self.rows:
                self.set_status(o.step, f"{o.status} {fmt_seconds(o.elapsed_s)}")
        self.status_var.set(head[0])
        self.master.tk.call(str(self.notebook), "select", str(self.report_tab))
        first = next((o.step for o in rep.outcomes if o.toolcert is not None or o.status != "PASS"), None)
        if first is not None:
            self.tree.selection_set(first)
        self.show_detail()

    def current_tab(self) -> str:
        return str(self.master.tk.call(str(self.notebook), "select"))

    def outcome(self, sid: str) -> Optional[OutcomeLike]:
        if self.report is None:
            return None
        return next((o for o in self.report.outcomes if o.step == sid), None)

    def show_detail(self) -> None:
        sel = self.tree.selection()
        o = self.outcome(sel[0]) if sel else None
        for w in self.violations_frame.winfo_children():
            w.destroy()
        self.violation_buttons = {}
        if o is None:
            self.set_text(self.detail_text, "")
            return
        lines = [f"Step {o.step}: {o.status}, {fmt_seconds(o.elapsed_s)}, exit code {o.exit_code}", "",
                 o.summary, ""]
        if o.waivers:
            lines += ["Waivers applied to this step:"] + [waiver_line(w) for w in o.waivers] + [""]
        if o.toolcert is not None:
            lines += toolcert_summary(o.toolcert)
        else:
            lines.append("Not a tool step: no run certificate.")
        self.set_text(self.detail_text, "\n".join(lines))
        waived = {(w.get("step", o.step), w.get("rule", ""), w.get("item", "")) for w in o.waivers}
        vs = self.backend.violations(o)
        if not vs:
            ttk.Label(self.violations_frame, text="none").pack(anchor="w")
        for v in vs:
            self._add_violation(v, (v.step, v.rule, v.item) in waived)

    def _add_violation(self, v: Violation, waived: bool) -> None:
        row = ttk.Frame(self.violations_frame)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=f"{v.rule}  {v.item}\n{v.msg}", wraplength=290, justify="left").pack(
            side="left", anchor="w")
        if waived:
            ttk.Label(row, text="WAIVED", foreground=COLORS["WAIVED"]).pack(side="right")
        elif v.overridable:
            b = ttk.Button(row, text="Override...", command=lambda: self.open_override(v))
            b.pack(side="right")
            self.violation_buttons[(v.step, v.rule, v.item)] = b
        else:
            ttk.Label(row, text="cannot be overridden", foreground=COLORS["FAIL"]).pack(side="right")

    def open_override(self, v: Violation) -> "OverrideDialog":
        if self.dialog is not None and self.dialog.top.winfo_exists():
            self.dialog.top.destroy()
        self.dialog = OverrideDialog(self, v)
        return self.dialog

    # -------------------------------------------------------------- override history tab

    def _build_history_tab(self) -> None:
        top = ttk.Frame(self.history_tab)
        top.pack(fill="x", padx=6, pady=6)
        self.chain_var = tk.StringVar(self.master, value="")
        self.chain_label = ttk.Label(top, textvariable=self.chain_var)
        self.chain_label.pack(side="left")
        ttk.Button(top, text="Refresh", command=self.refresh_history).pack(side="right")
        cols = ("event", "step", "rule", "item", "reason", "by", "expires", "run")
        self.history_tree = ttk.Treeview(self.history_tab, columns=cols)
        self.history_tree.heading("#0", text="time")
        self.history_tree.column("#0", width=170)
        for c in cols:
            self.history_tree.heading(c, text=c)
            self.history_tree.column(c, width=110)
        self.history_tree.pack(fill="both", expand=True, padx=6, pady=6)

    def refresh_history(self) -> None:
        rows, problems = history(self.backend.root)
        self.history_tree.delete(*self.history_tree.get_children())
        for d in rows:
            self.history_tree.insert("", "end", text=str(d.get("time", "")), values=tuple(
                str(d.get(k) if d.get(k) is not None else "") for k in
                ("event", "step", "rule", "item", "reason", "by", "expires", "run_id")))
        if problems:
            self.chain_var.set(f"Hash chain BROKEN ({len(rows)} lines): " + "; ".join(problems))
            self.chain_label.configure(foreground=COLORS["FAIL"])
        elif rows:
            self.chain_var.set(f"Hash chain intact: {len(rows)} line(s), {overrides.log_path(self.backend.root)}")
            self.chain_label.configure(foreground=COLORS["PASS"])
        else:
            self.chain_var.set(f"No overrides logged yet ({overrides.log_path(self.backend.root)}).")
            self.chain_label.configure(foreground=COLORS[""])


class OverrideDialog:
    """Override one G8 violation: shows step, rule, item; optional reason; expiry 1 to 90 days."""

    def __init__(self, app: App, v: Violation) -> None:
        self.app = app
        self.violation = v
        self.written: Optional[Dict[str, object]] = None
        top = tk.Toplevel(app.master)
        self.top = top
        top.title("Override a G8 violation")
        top.transient(app.master)
        frm = ttk.Frame(top, padding=10)
        frm.pack(fill="both", expand=True)
        for i, (k, val) in enumerate((("Step", v.step), ("Rule", v.rule), ("Item", v.item),
                                      ("Violation", v.msg))):
            ttk.Label(frm, text=k + ":").grid(row=i, column=0, sticky="nw")
            ttk.Label(frm, text=val, wraplength=420, justify="left").grid(row=i, column=1, sticky="w")
        ttk.Label(frm, text="Reason (optional):").grid(row=4, column=0, sticky="nw", pady=(8, 0))
        self.reason = tk.Text(frm, height=4, width=52, wrap="word")
        self.reason.grid(row=4, column=1, sticky="we", pady=(8, 0))
        ttk.Label(frm, text=f"Expires in (days, at most {overrides.MAX_DAYS}):").grid(row=5, column=0, sticky="w")
        self.days = tk.StringVar(top, value=str(DEFAULT_EXPIRY_DAYS))
        self.days_box = ttk.Spinbox(frm, from_=1, to=overrides.MAX_DAYS, textvariable=self.days, width=6)
        self.days_box.grid(row=5, column=1, sticky="w")
        self.until = tk.StringVar(top, value="")
        ttk.Label(frm, textvariable=self.until).grid(row=6, column=1, sticky="w")
        self.days.trace_add("write", self._days_changed)
        self._update_until()
        ttk.Label(frm, text="The violation will be reported as WAIVED, never as PASS. A blank reason is "
                            f"recorded as \"{overrides.NO_REASON}\".", wraplength=520).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.error = tk.StringVar(top, value="")
        ttk.Label(frm, textvariable=self.error, foreground=COLORS["FAIL"], wraplength=520).grid(
            row=8, column=0, columnspan=2, sticky="w")
        btns = ttk.Frame(frm)
        btns.grid(row=9, column=0, columnspan=2, sticky="e", pady=(8, 0))
        self.ok_button = ttk.Button(btns, text="Write override", command=self.submit)
        self.ok_button.pack(side="right")
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right", padx=4)

    def _days_changed(self, *_args: str) -> None:
        self._update_until()

    def _days(self) -> Optional[int]:
        try:
            return int(self.days.get().strip())
        except ValueError:
            return None

    def _update_until(self) -> None:
        n = self._days()
        if n is None or not 1 <= n <= overrides.MAX_DAYS:
            self.until.set(f"enter a whole number of days from 1 to {overrides.MAX_DAYS}")
        else:
            self.until.set(f"until {(_dt.date.today() + _dt.timedelta(days=n)).isoformat()}")

    def submit(self) -> bool:
        n = self._days()
        if n is None:
            self.error.set(f"Expiry must be a whole number of days from 1 to {overrides.MAX_DAYS}.")
            return False
        reason = self.reason.get("1.0", "end").strip()
        try:
            o = make_override(self.violation, self.app.backend.root, reason, n)
            line = overrides.create(self.app.backend.root, o)
        except overrides.OverrideError as e:
            self.error.set(f"Not written: {e}")
            return False
        self.written = as_dict(line)
        self.app.status_var.set(f"Override written for {o.step} {o.rule} {o.item} until {o.expires} "
                                f"(reason: {o.reason}); it applies from the next run.")
        self.app.refresh_history()
        self.top.destroy()
        return True


# ------------------------------------------------------------------ the real runner

class RunnerBackend:
    """Adapter from the window to custodes_cert.runner (docs/plans/RUNNER_API.md)."""

    def __init__(self, root: Path, report_dir: Optional[Path] = None) -> None:
        self._root = root
        self._report_dir = report_dir   # None: the runner's default (custodiet-report under the root)

    @property
    def root(self) -> Path:
        return self._root

    def load_registry(self) -> RegistryLike:
        from . import runner
        return runner.load_registry(self._root)

    def tool_status(self, reg: RegistryLike) -> Mapping[str, ToolStatusLike]:
        from . import runner
        assert isinstance(reg, runner.Registry)
        return runner.tool_status(reg, self._root)

    def save_config(self, path: Path, opts: Options) -> None:
        from . import runner
        runner.save_config(path, runner.RunConfig(steps=list(opts.steps), jobs=opts.jobs,
                                                  strict_types=opts.strict_types))

    def run(self, reg: RegistryLike, opts: Options, on_event: EventSink,
            cancel: threading.Event) -> ReportLike:
        from . import runner
        assert isinstance(reg, runner.Registry)
        cfg = runner.RunConfig(steps=list(opts.steps), jobs=opts.jobs, strict_types=opts.strict_types)
        if self._report_dir is not None:
            cfg.report_dir = self._report_dir
        return runner.run(reg, cfg, self._root, on_event=on_event, cancel=cancel)

    def violations(self, outcome: OutcomeLike) -> List[Violation]:
        if outcome.toolcert is None:
            return []
        return g8_violations(self._root, outcome.toolcert)


def g8_violations(root: Path, cert_path: Path) -> List[Violation]:
    """Ask gates/g8_scope.py (in a separate process) for the violations of one run certificate."""
    import subprocess
    script = root / "gates" / "g8_scope.py"
    if not script.is_file():
        return []
    r = subprocess.run([sys.executable, str(script), "--cert", str(cert_path), "--root", str(root)],
                       capture_output=True, text=True, cwd=root, timeout=300)
    try:
        raw: object = json.loads(cert_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    cert = as_dict(raw) or {}
    out: List[Violation] = []
    for line in r.stdout.splitlines():
        if line.startswith("FAIL  G8: [") or line.startswith("WAIVED G8: ["):
            v = parse_g8_line(line.split(" | reason:", 1)[0])
            if v is not None:
                out.append(Violation(v.step, v.rule, v.item, v.msg, binding_value(v, cert, root)))
    return out


def binding_value(v: Violation, cert: Mapping[str, object], root: Path) -> Optional[str]:
    """The string an override of a non-file item binds to, as gates/g8_scope.py `check` defines it
    (`V.value`): `families:<x>` or `items:<x>` for scope findings, `<tool>@<version>` for version_pin,
    the canonical coverage object for coverage. None for a file item (the file's bytes are hashed).
    If this ever drifts from G8, G8 refuses the override as bound to the wrong hash: it fails closed."""
    if v.rule in ("scope_missing", "scope_extra") and not (root / v.item).is_file():
        for key in ("families", "items"):
            for scope in (as_dict(cert.get("scope_declared")), as_dict(cert.get("scope_actual"))):
                vals = as_list(scope.get(key)) if scope is not None else None
                if vals is not None and v.item in [str(x) for x in vals]:
                    return f"{key}:{v.item}"
    if v.rule == "version_pin":
        return f"{v.item}@{cert.get('version')}"
    if v.rule == "coverage":
        cov = as_dict(cert.get("coverage"))
        if cov is not None:
            return canonical(cov)
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet gui", description="The custodiet desktop window.")
    ap.add_argument("--root", help="the checkout (default: found from the current directory)")
    a = ap.parse_args(argv)
    from . import runner
    try:
        root = Path(a.root).resolve() if a.root else runner.find_root()
    except Exception as e:  # find_root explains that a checkout or a workspace is needed
        print(f"custodiet gui: {e}", file=sys.stderr)
        return 2
    try:
        load_tk()
    except NoTk as e:   # one line naming the package, exit 2, no traceback (v0.1.8.2 item 2)
        print(str(e), file=sys.stderr)
        return 2
    try:
        master = tk.Tk()
    except tk.TclError as e:   # Tk is installed but no window can open (no display): one line as well
        print(f"custodiet gui: cannot open a window: {e}", file=sys.stderr)
        return 2
    try:
        App(master, RunnerBackend(root))
    except Exception as e:  # e.g. steps.toml missing or invalid: say why instead of a traceback
        master.destroy()
        print(f"custodiet gui: cannot start in {root}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    master.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
