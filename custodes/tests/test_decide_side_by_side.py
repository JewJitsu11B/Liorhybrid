"""G3 before and after its decisions moved to custodes-decide, side by side: the whole gate of commit 31fe6529, which
decided in Python (tests/reference_decide.py), and today's, on the same project, the same ledger faults and the same
answers of the tools. Equal in every case: exit code, findings, what was exported, what was sent to path B, the notes, and
every entry of the ledger. Where today's is stricter on purpose, the case says so, and no case may be looser.

Lean's part of a run is replaced as in tests/test_hotfix_acceptance.py (one stored export under another theorem name per
unit); here path B runs through check_olean, over a planted output of leanchecker."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declcert, declledger as dl, declseed, keycompat as kc  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import Report  # noqa: E402
from tests import reference_decide as ref, test_hotfix_acceptance as hot, test_key_closure as closure  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402

pytestmark = hot.pytestmark
LEAN_OK = "Lean default kernel accepts the solution"


@dataclass
class Tools:
    """What the replaced tools say: exit code and output; None stands for the good answer."""
    lean: tuple[int, str] | None = None
    nanoda: tuple[int, str] | None = None
    pathb: Callable[[list[str]], tuple[int, list[str]]] | None = None      # requested prefixes -> exit code, replayed modules
    touch_copy: bool = False                                              # the kernels' copy changes while they read it
    more: list[dict[str, object]] = field(default_factory=list[dict[str, object]])      # lines appended to every export


class Side(hot.World):
    """The world of the hotfix tests, for one of the two gates."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch, gate: ModuleType) -> None:
        def no_compat(*_: object) -> None:
            return None
        self.gate = gate
        self.tools = Tools()
        self.as_release = True
        mp.setattr(hot, "g3", gate)
        mp.setattr(closure, "g3", gate)
        mp.setattr(kc, "install_g3", no_compat)                 # it wraps today's gate only (tests/test_keycompat.py)
        self.olean = gate.check_olean
        mp.setattr(gate, "UNIT_JOBS", 1)                        # so that the lines of the ledger have one order
        if gate is ref.G3:
            audit = declseed.audit

            def of_the_old_class(lg: Any, policy: str) -> list[tuple[str, str]]:
                return audit(dl.Ledger(lg.store, dl.EMPTY, lg.certs, lg.revoked, lg.batches, lg.units, lg.pathb), policy)
            mp.setattr(declseed, "audit", of_the_old_class)
        tmp.mkdir()
        super().__init__(tmp, mp)

    def no_lean(self, mp: pytest.MonkeyPatch, done: hot.Run, project: Path) -> None:
        super().no_lean(mp, done, project)
        gate, tools = self.gate, self.tools
        kernels, export = gate._timed, gate.export_modules      # the replaced ones

        def timed(cmd: list[str], cwd: Path, cap: str | None = None) -> tuple[subprocess.CompletedProcess[str], float]:
            r, s = kernels(cmd, cwd, cap)
            lean = "--from-export" in cmd
            said = tools.lean if lean else tools.nanoda
            if tools.touch_copy and lean:
                copy = Path(cmd[cmd.index("--from-export") + 1])
                other = copy.with_name(copy.name + ".changed")
                other.write_bytes(copy.read_bytes() + b"\n")
                other.replace(copy)                 # in one step: nanoda reads it at the same time, and never a half-written one
            return (r if said is None else subprocess.CompletedProcess(cmd, said[0], said[1], "")), s

        def olean(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path) -> tuple[int, str, float]:
            del lp, fresh, cwd
            named = [hot.lean_name(t, host) for t in targets]
            done.pathb.update(named)
            code, mods = tools.pathb(targets) if tools.pathb is not None else (0, targets)
            return code, "".join(f"replaying {m}\n" for m in mods), 0.0

        def exported(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
            export(host, mods, extra, out, roots)
            last = max(json.loads(x)["in"] for x in out.read_text(encoding="utf-8").splitlines() if x.startswith('{"in"'))
            with open(out, "a", encoding="utf-8") as fh:
                fh.writelines(json.dumps(x, separators=(",", ":")).replace("-1", str(last + 1)) + "\n" for x in tools.more)

        def top(modules: list[str]) -> list[str]:
            return list(modules)

        for name, fn in {"_timed": timed, "leanchecker_olean": olean, "export_modules": exported, "top_prefixes": top,
                         "check_olean": self.olean}.items():
            mp.setattr(gate, name, fn)
        if not self.as_release:
            mp.setattr(sys, "argv", [x for x in sys.argv if x != "--release"])

    def release(self, project: Any = None) -> hot.Run:
        # World.release sets argv after no_lean: a plain run is asked for through the gate's own reading of it
        if self.as_release:
            return super().release(project)
        gate = self.gate
        with self.mp.context() as mp:
            real = gate.replay

            def plain(a: Any, t: Any, cfg: Any, fresh: bool, release: bool, run_id: str, rep: Any) -> int:
                del release
                return int(real(a, t, cfg, fresh, False, run_id, rep))
            mp.setattr(gate, "replay", plain)
            return super().release(project)

    # ---- the ledger

    def lines(self) -> list[dict[str, Any]]:
        p = self.store / dl.LEDGER
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []

    def keys(self, op: str) -> list[str]:
        return [str(x["key"]) for x in self.lines() if x["op"] == op]

    def append(self, *entries: Mapping[str, object]) -> None:
        dl.append(self.store, self.co, self.co, [dict(e) for e in entries], self.key)

    def revoke(self, *keys: str, reason: str = "planted") -> None:
        self.append(*({"op": "revoke", "key": k, "reason": reason} for k in keys))

    def nodes(self) -> list[str]:
        """The node keys of the library unit, in its order."""
        return [str(k) for k in json.loads(self.unit_record().read_text(encoding="utf-8"))["node_keys"]]

    def rewrite(self, **changed: object) -> None:
        """The library's record with other fields (None: without it), entered in the ledger as it should be."""
        f = self.unit_record()
        doc = {k: v for k, v in {**json.loads(f.read_text(encoding="utf-8")), **changed}.items() if v is not None}
        f.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        self.append({"op": "unit", "key": f.stem, "file": f"units/{f.name}", "cert": dl.sha256_file(f)})


def clean(text: str, w: Side) -> str:
    """Text without what differs between any two runs: paths, times, hashes of keys that hold the gate's own code."""
    text = re.sub(r"\d+\.\d+ s\b", "# s", text.replace(str(w.tmp), "<tmp>"))
    text = re.sub(r"(ledger unit |node key |unit |units/)[0-9a-f]{16,64}", r"\1#", text)
    return re.sub(r"\b[0-9a-f]{12,64}\b", "#", re.sub(r"g3-\w+", "g3-#", text))


@dataclass
class Case:
    """What is done to a verified ledger (None: an empty one), what the tools say then, and the kind of run."""
    fault: Callable[[Side], None] | None = None
    tools: Tools = field(default_factory=Tools)
    mode: str = "release"                       # release, cold (release), plain
    empty: bool = False


def result(gate: ModuleType, case: Case, tmp: Path, mp: pytest.MonkeyPatch) -> dict[str, object]:
    with mp.context() as inner:
        w = Side(tmp, inner, gate)
        if not case.empty:
            w.verified()
        if case.fault is not None:
            case.fault(w)
        before = len(w.lines())
        w.tools, w.as_release = case.tools, case.mode != "plain"
        if case.mode == "cold":
            inner.setenv(g3.RELEASE_COLD_ENV, "1")
        r = w.release()
        new = w.lines()[before:]
        return {"code": r.code, "exported": sorted(r.units), "path B": sorted(r.pathb),
                "findings": sorted(clean(r.findings, w).splitlines()), "notes": sorted(clean(r.notes, w).splitlines()),
                "certified": sorted(str(x["key"]) for x in new if x["op"] == "cert"),
                "entries": sorted((x["op"], str(x.get("module", ""))) for x in new)}


def both(case: Case, tmp: Path, mp: pytest.MonkeyPatch) -> tuple[dict[str, object], dict[str, object]]:
    return result(ref.G3, case, tmp / "old", mp), result(g3, case, tmp / "new", mp)


def differences(old: dict[str, object], new: dict[str, object]) -> list[str]:
    """What stands on one side only, line by line."""
    out: list[str] = []
    for k in old:
        a, b = ([str(x) for x in cast("list[object]", v)] if isinstance(v, list) else [str(v)] for v in (old[k], new[k]))
        out += [f"{k}, {side}: {x}" for side, one, other in (("before", a, b), ("now", b, a)) for x in one if x not in other]
        if not out and a != b:
            out.append(f"{k}: in another number")
    return out


# ------------------------------------------------------------------------------------------------- the faults

def bundles(w: Side) -> list[Path]:
    return [w.alex / str(x["file"]) for x in w.lines() if x["op"] == "batch"]


def edit_source(w: Side) -> None:
    with open(w.project.host / "Own/B.lean", "a", encoding="utf-8") as fh:
        fh.write("theorem hotfix : True := trivial\n")


def revoke_node(i: int) -> Callable[[Side], None]:
    def fault(w: Side) -> None:
        w.revoke(w.nodes()[i])
    return fault


def revoke_all(op: str) -> Callable[[Side], None]:
    def fault(w: Side) -> None:
        w.revoke(*w.keys(op))
    return fault


def revoke_units_without_a_reason(w: Side) -> None:
    w.revoke(*w.keys("unit"), reason="")


def three_files_named(w: Side) -> None:
    """The library's record vouches for three of the four files of its cached export; all four lie there."""
    files = json.loads(w.unit_record().read_text(encoding="utf-8"))["files"]
    w.rewrite(files={k: v for k, v in files.items() if k != "x.digest"})


def revoke_first(op: str) -> Callable[[Side], None]:
    def fault(w: Side) -> None:
        w.revoke(w.keys(op)[0])
    return fault


def file_fault(which: Callable[[Side], Path], how: str) -> Callable[[Side], None]:
    def fault(w: Side) -> None:
        p = which(w)
        if how == "missing":
            p.unlink()
        elif p.name == "x.ndjson":                  # one more name that nothing uses: the export can still be read
            last = max(json.loads(x)["in"] for x in p.read_text(encoding="utf-8").splitlines() if x.startswith('{"in"'))
            p.write_text(p.read_text(encoding="utf-8") + f'{{"in":{last + 1},"str":{{"pre":0,"str":"planted"}}}}\n', encoding="utf-8")
        else:
            p.write_bytes(p.read_bytes() + b"\n")
    return fault


def cached(w: Side) -> Path:
    return w.store / "exports" / w.unit_record().stem / "x.ndjson"


def together(*faults: Callable[[Side], None]) -> Callable[[Side], None]:
    def fault(w: Side) -> None:
        for f in faults:
            f(w)
    return fault


def certified_again_after_a_revocation(w: Side) -> None:
    k = w.nodes()[0]
    w.revoke(k)
    b = next(x for x in w.lines() if x["op"] == "batch")
    w.append({"op": "batch", "file": b["file"], "cert": b["cert"]}, {"op": "cert", "key": k, "b": "last"})


def in_the_wrong_order(w: Side) -> None:
    """A second ledger in which the same keys are certified backwards, dependents first."""
    keys, b = w.nodes(), next(x for x in w.lines() if x["op"] == "batch")
    for p in (w.store / dl.LEDGER, w.store / dl.HEAD, w.tmp / "pin" / "ledger.pin"):
        p.unlink()
    w.append({"op": "batch", "file": b["file"], "cert": b["cert"]},
             *({"op": "cert", "key": k, "b": "last"} for k in reversed(keys)))


def only_some_certified(w: Side) -> None:
    keys, b = w.nodes(), next(x for x in w.lines() if x["op"] == "batch")
    for p in (w.store / dl.LEDGER, w.store / dl.HEAD, w.tmp / "pin" / "ledger.pin"):
        p.unlink()
    w.append({"op": "batch", "file": b["file"], "cert": b["cert"]}, {"op": "cert", "key": keys[-1], "b": "last"})


def off(w: Side) -> None:
    w.mp.setenv(dl.OFF_ENV, "off")


LEDGER: dict[str, Callable[[Side], None] | None] = {
    "nothing": None, "first node revoked": revoke_node(0), "last node revoked": revoke_node(-1),
    "every node revoked": revoke_all("cert"), "unit revoked": revoke_first("unit"), "every unit revoked": revoke_all("unit"),
    "every unit revoked without a reason": revoke_units_without_a_reason,
    "record names three cached files": three_files_named,
    "record names three cached files, node revoked": together(three_files_named, revoke_node(0)),
    "path B revoked": revoke_first("pathb"), "every path B revoked": revoke_all("pathb"),
    "node and path B revoked": together(revoke_node(0), revoke_first("pathb")),
    "certified again after a revocation": certified_again_after_a_revocation,
    "record altered": file_fault(hot.World.unit_record, "altered"), "record missing": file_fault(hot.World.unit_record, "missing"),
    "record of another key": lambda w: w.rewrite(key="0" * 64), "record without decls": lambda w: w.rewrite(decls=None),
    "record without keys": lambda w: w.rewrite(node_keys=None),
    "cache altered": file_fault(cached, "altered"), "cache missing": file_fault(cached, "missing"),
    "cache altered, node revoked": together(revoke_node(0), file_fault(cached, "altered")),
    "cache missing, node revoked": together(revoke_node(0), file_fault(cached, "missing")),
    "certificate altered": file_fault(lambda w: bundles(w)[0], "altered"),
    "certificate missing": file_fault(lambda w: bundles(w)[-1], "missing"),
    "source edited": edit_source, "source edited, node revoked": together(edit_source, revoke_node(0)),
    "source edited, certificate altered": together(edit_source, file_fault(lambda w: bundles(w)[0], "altered")),
    "certified in the wrong order": in_the_wrong_order, "only the last certified": only_some_certified, "ledger off": off,
}


@pytest.mark.parametrize("mode", ["release", "cold", "plain"])
@pytest.mark.parametrize("fault", LEDGER)
def test_the_same_with_each_fault_of_the_ledger(fault: str, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = both(Case(LEDGER[fault], mode=mode), tmp_path, monkeypatch)
    assert differences(old, new) == []


def axiom(name: str, at: int = -1) -> list[dict[str, object]]:       # -1: the next free number of the export
    return [{"in": at, "str": {"pre": 0, "str": name}}, {"axiom": {"name": at, "levelParams": [], "type": 0, "isUnsafe": False}}]


def nd(n: int) -> str:
    return f"Checked {n} declarations with no typechecker errors"


TOOLS: dict[str, Tools] = {
    "Lean refuses": Tools(lean=(1, "error")), "Lean says yes and fails": Tools(lean=(1, LEAN_OK)),
    "Lean says nothing": Tools(lean=(0, "")), "Lean killed": Tools(lean=(-9, "")), "Lean killed after its yes": Tools(lean=(-9, LEAN_OK)),
    "nanoda refuses": Tools(nanoda=(1, "error")), "nanoda says nothing": Tools(nanoda=(0, "")), "nanoda killed": Tools(nanoda=(-15, "")),
    "nanoda checked one": Tools(nanoda=(0, nd(1))), "nanoda checked none": Tools(nanoda=(0, nd(0))),
    "nanoda fails after its count": Tools(nanoda=(2, nd(1))), "both refuse": Tools(lean=(1, "a"), nanoda=(1, "b")),
    "path B refuses": Tools(pathb=lambda t: (1, t)), "path B killed": Tools(pathb=lambda t: (-9, t)),
    "path B replays nothing": Tools(pathb=lambda t: (0, [])), "path B leaves one out": Tools(pathb=lambda t: (0, t[1:])),
    "path B replays more": Tools(pathb=lambda t: (0, [*t, "Another.Module"])),
    "path B refuses after leaving one out": Tools(pathb=lambda t: (1, t[1:])),
    "the copy changes": Tools(touch_copy=True), "an axiom": Tools(more=axiom("sorryAx")),
    "an axiom that reads like a permitted one": Tools(more=axiom("Classical.choice")),
}


@pytest.mark.parametrize("on", ["an empty ledger", "every node revoked", "source edited", "path B revoked"])
@pytest.mark.parametrize("said", TOOLS)
def test_the_same_with_each_answer_of_the_tools(said: str, on: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = on == "an empty ledger"
    old, new = both(Case(None if empty else LEDGER[on], TOOLS[said], empty=empty), tmp_path, monkeypatch)
    assert differences(old, new) == []
    if empty and said != "path B replays more":
        assert new["code"] == 1 and new["entries"] == []


@pytest.mark.parametrize("mode", ["release", "cold", "plain"])
@pytest.mark.parametrize("on", ["an empty ledger", "first node revoked", "path B revoked", "node and path B revoked"])
@pytest.mark.parametrize("how", ["not written", "outside the store"])
def test_the_same_without_a_bundle_in_the_store(how: str, on: str, mode: str, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """No certificate file stands behind the run: nothing is entered as certified by one."""
    real = declcert.write_bundle

    def fault(w: Side) -> None:
        if on != "an empty ledger":
            cast("Callable[[Side], None]", LEDGER[on])(w)

        def refuse(*a: object) -> Path:
            raise OSError("disk full")

        def elsewhere(d: Path, *a: Any) -> Path:
            (w.tmp / "else").mkdir(exist_ok=True)
            return real(w.tmp / "else", *a)
        w.mp.setattr(declcert, "write_bundle", refuse if how == "not written" else elsewhere)
    old, new = both(Case(fault, mode=mode, empty=on == "an empty ledger"), tmp_path, monkeypatch)
    assert differences(old, new) == []
    assert new["certified"] == []


# ----------------------------------------------------------------------------- the copy for the kernels, altered by hand

Lines = list[str]


def the_axiom(change: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[Lines, int], Lines]:
    """`change` on the theorem that rewrite_export turned into an axiom (line `i`)."""
    def alter(lines: Lines, i: int) -> Lines:
        return [*lines[:i], json.dumps(change(json.loads(lines[i])), separators=(",", ":")), *lines[i + 1:]]
    return alter


def fields(**changed: Callable[[dict[str, Any]], object]) -> Callable[[Lines, int], Lines]:
    return the_axiom(lambda x: {"axiom": {**x["axiom"], **{k: f(x["axiom"]) for k, f in changed.items()}}})


def first_with(kind: str, change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> Callable[[Lines, int], Lines]:
    """`change` on the first other line that has the entry `kind`; None leaves it out."""
    def alter(lines: Lines, i: int) -> Lines:
        j = next(j for j, x in enumerate(lines) if j != i and kind in json.loads(x))
        new = change(json.loads(lines[j]))
        return [*lines[:j], *([] if new is None else [json.dumps(new, separators=(",", ":"))]), *lines[j + 1:]]
    return alter


CONTENT = "changed the name, universe parameters or type of twice_zero"
NOT_AXIOM = "into something other than an axiom"
NO_DECLARATION = "which is not a declaration"
COPIES: dict[str, tuple[Callable[[Lines, int], Lines], str]] = {       # what is altered -> what the finding says
    "another type": (fields(type=lambda a: a["type"] + 1), CONTENT),
    "another name": (fields(name=lambda a: a["name"] - 1), CONTENT),
    "one more universe parameter": (fields(levelParams=lambda a: [*a["levelParams"], 1]), CONTENT),
    "marked unsafe": (fields(isUnsafe=lambda a: True), CONTENT),           # stricter than the old gate, which took it
    "a type that is no number": (fields(type=lambda a: True), NOT_AXIOM),
    "a definition instead": (the_axiom(lambda x: {"def": {**x["axiom"], "value": 0}}), NOT_AXIOM),
    "another value of a definition": (first_with("def", lambda x: {"def": {**x["def"], "value": 0}}), NOT_AXIOM),
    "the text of a name": (first_with("str", lambda x: {**x, "str": {**x["str"], "str": x["str"]["str"] + "x"}}), NO_DECLARATION),
    "an expression": (first_with("app", lambda x: {**x, "app": {**x["app"], "fn": x["app"]["arg"]}}), NO_DECLARATION),
    "a line left out": (first_with("def", lambda x: None), NO_DECLARATION),
    "a line more": (lambda lines, i: [*lines, lines[-1]], NO_DECLARATION),
}


@pytest.mark.parametrize("what", ["nothing", *COPIES])
def test_an_altered_copy_does_not_go_to_the_kernels(what: str, tmp_path: Path) -> None:
    """The stored export with one certified theorem made an axiom, then altered in one place: a finding for each."""
    facts = g3.declcert_facts(hot.EXPORT)
    keys = declcert.compute_keys(facts, "t", {p: "0" * 64 for p in declcert.PIN_NAMES}, "p")
    theorem, copy = max(n for n, f in facts.items() if f.kind == "thm"), tmp_path / "copy"
    assert g3.rewrite_export(hot.EXPORT, copy, {theorem}) == 1
    before, lines = (p.read_text(encoding="utf-8").splitlines() for p in (hot.EXPORT, copy))
    at = next(i for i, (a, b) in enumerate(zip(before, lines, strict=True)) if a != b)
    if what != "nothing":
        copy.write_text("\n".join(COPIES[what][0](lines, at)) + "\n", encoding="utf-8")
    plan = [f"F {'0' * 64} {'0' * 64}", *(f"N {i} 0 0 0" for i, _ in enumerate(dict.fromkeys(keys.values()), 1))]      # all count
    rep = Report("G3")
    copied = g3.judge_copy("u", rep, g3.scan_export(copy)["axioms"], plan, hot.EXPORT, copy, facts, keys)
    if what == "nothing":
        assert copied.axioms == {theorem} and rep.findings == []
    else:
        assert any(COPIES[what][1] in f for f in rep.findings), rep.findings


@pytest.mark.parametrize("what", ["a record that names no key", "a record that names no files"])
def test_where_today_is_stricter(what: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Python took "every key counts" as shown for a record without any key, and did not miss the list of cached files."""
    changed: dict[str, object] = {"node_keys": []} if "key" in what else {"files": None}

    def fault(w: Side) -> None:
        w.rewrite(**changed)
    old, new = both(Case(fault, mode="plain"), tmp_path, monkeypatch)
    reused, checked = ("library (3 modules): REUSED BY KEY", "library (3 modules): 1 roots, closure")
    assert old["code"] == 0 and reused in str(old["notes"]) and checked not in str(old["notes"])
    assert reused not in str(new["notes"]) and checked in str(new["notes"])
    assert (new["code"] == 1) == ("files" in what)


SABOTAGE = {        # one line of `go` or of the last look -> the case that must then differ
    "stale modules not replayed": ('stale = [m for m, w in zip(mods, look.modules, strict=True) if w != "reused"]', "stale = []",
                                   Case(LEDGER["path B revoked"])),
    "path B not asked": ('todo = [m for m, w in zip(mods, a.words["M"], strict=True) if w != "reused"]', "todo = []", Case(empty=True)),
    "reused modules replayed": ('todo = [m for m, w in zip(mods, a.words["M"], strict=True) if w != "reused"]', "todo = mods",
                                Case(LEDGER["first node revoked"])),
    "known modules recorded again": ('if w == "replay-new"]', 'if w != "reused"]', Case(mode="cold")),
    "recorded without asking": ('if a.yes("append"):', "if True:", Case(None, TOOLS["path B refuses"], empty=True)),
    "path B's facts kept back": ('ran = [check_olean(label, uhost, todo, extra, fresh, urep, ud)]',
                                 'check_olean(label, uhost, todo, extra, fresh, urep, ud)', Case(empty=True)),
    "the record not looked at": ("if look is not None and look.record is not None and look.whole:",
                                 "if look is not None and look.record is not None:", Case(LEDGER["first node revoked"])),
    "the altered cache used": ("                    if look.cached:\n", "                    if look.record:\n",
                               Case(LEDGER["cache altered, node revoked"], mode="plain")),
    "a wrong count": ("lrun.pathb_reused += len(mods) - len(todo)", "lrun.pathb_reused += len(mods)", Case(LEDGER["source edited"])),
}


@pytest.mark.parametrize("what", SABOTAGE)
def test_sabotage_of_what_is_done_with_the_answer(what: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old_text, new_text, case = SABOTAGE[what]
    with monkeypatch.context() as mp:
        mutate(mp, g3, "replay", old_text, new_text)
        old, new = both(case, tmp_path, mp)
    assert new != old


def test_sabotage_of_the_last_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A release in which a key is revoked while it runs: the last look finds it, in both; without the question it is lost."""
    def run(gate: ModuleType, tmp: Path) -> tuple[int, str]:
        with monkeypatch.context() as mp:
            w = Side(tmp, mp, gate)
            w.verified()
            real, done = gate.open_ledger_run, list[int]()

            def opened(*a: object) -> object:
                lrun = real(*a)
                if not done:
                    done.append(1)
                    w.revoke(w.nodes()[0])          # after this run has opened the ledger
                return lrun
            mp.setattr(gate, "open_ledger_run", opened)
            r = w.release()
            return r.code, clean(r.findings, w)
    old, new = run(ref.G3, tmp_path / "old"), run(g3, tmp_path / "new")
    assert old == new and new[0] == 1 and "not alive in the ledger" in new[1]
    mutate(monkeypatch, g3, "finish_ledger", "declledger.node_problems(lg, sorted(c.node_keys))", "({}, True)")
    assert run(g3, tmp_path / "blind")[0] == 0


def test_the_two_gates_are_the_two() -> None:
    old = (REPO / "tests" / "fixtures" / "g3_replay_31fe6529.py").read_bytes()
    assert Path(str(ref.G3.__file__)).read_bytes() == old and hashlib.sha256(old).digest() != hashlib.sha256(
        (REPO / "gates" / "g3_replay.py").read_bytes()).digest()
    assert ref.G3.declledger is ref.DL and not hasattr(ref.G3, "decide") and hasattr(ref.DL.Ledger, "reuse_problem")
