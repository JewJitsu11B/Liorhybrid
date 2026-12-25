"""A G3 key does not depend on where a certificate or a standalone file stands in its list (v0.1.9 step K2).

replay() names each source it compiles by its content (g3_replay.content_module); up to v0.1.8 the name held the
position (G3Cert0, G3File0) and is part of the unit and path B keys, so a certificate that sorted first re-keyed all
others. First part: whole release runs on the stand-in world of tests/test_hotfix_acceptance.py (the real gate, keys
and signed ledger; Lean replaced). Second part: every input that can change a verdict still changes both keys, one
case per input. No Lean, no network."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declledger, emit, keycompat  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import ALLOWED_AXIOMS  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402
from tests.test_hotfix_acceptance import EVERYTHING, FILES, NOTHING, World  # noqa: E402
from tests.test_key_closure import LIB, Project  # noqa: E402
from tools import reuse_forecast  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None or shutil.which("git") is None,
                                reason="no ssh-keygen or no git")
BUNDLED = REPO / "python" / "custodes_cert" / "selftest_certs"
CERTS = ("lp_optimal", "monoid_z4", "vote_borda")
FIRST = "det"                                                   # sorts before all of them


def header_modules(p: Project) -> None:
    """The modules the emitted certificates import, as a build leaves them; the first imports a package module."""
    for m in sorted({m for mods in emit.IMPORTS.values() for m in mods}):
        p.module(p.host, m.replace(".", "/"), "import Pkg.X\n" if m == "Custodes.Matrix.Transport" else "")


class Certified:
    """The world of the hotfix test with three certificates, verified once by a release run."""

    def __init__(self, w: World) -> None:
        self.w = w
        self.dir = w.project.host / "certs"
        self.dir.mkdir()
        header_modules(w.project)
        target = w.project.host / "target.toml"
        target.write_text(target.read_text(encoding="utf-8") + 'certs = true\n[certs]\ndirs = ["certs"]\n',
                          encoding="utf-8")
        for stem in CERTS:
            self.put(stem)

    def put(self, stem: str, name: str = "") -> None:
        shutil.copyfile(BUNDLED / f"{stem}.json", self.dir / f"{name or stem}.json")

    def verified(self) -> None:
        r = self.w.release()
        want = tuple(s | set(CERTS) for s in EVERYTHING)
        assert (r.code, r.findings, r.recomputed) == (0, "", want), r


@pytest.fixture
def certified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Certified]:
    yield Certified(World(tmp_path, monkeypatch))


@pytest.fixture
def plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    """The same world without certificates."""
    yield World(tmp_path, monkeypatch)


# ------------------------------------------------------------------------------------------- whole release runs

def test_a_certificate_added_first_is_the_only_one_checked(certified: Certified) -> None:
    certified.verified()
    certified.put(FIRST)
    r = certified.w.release()
    assert (r.code, r.recomputed) == (0, ({FIRST}, {FIRST})), r
    (certified.dir / f"{FIRST}.json").unlink()
    (certified.dir / f"{CERTS[0]}.json").unlink()               # a removed one moves the others up
    assert certified.w.release().recomputed == NOTHING
    (certified.dir / f"{CERTS[1]}.json").rename(certified.dir / "zz.json")
    r = certified.w.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r


@pytest.mark.parametrize("old_reader", [False, True], ids=["", "sabotage"])
def test_a_key_given_twice_is_refused(old_reader: bool, certified: Certified) -> None:
    """The last of the two is the right one, so a reader that keeps it (json.loads) checks the certificate and passes."""
    if old_reader:
        mutate(certified.w.mp, g3, "replay", 'schema.loads(p.read_text(encoding="utf-8"))', "json.loads(p.read_text())")
    p = certified.dir / f"{CERTS[0]}.json"
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace("{", '{"field": "another", ', 1), encoding="utf-8")
    assert '"field"' in text
    r = certified.w.release()
    said = f"cert {CERTS[0]}.json: " in r.findings and "key 'field' is written twice" in r.findings
    assert (r.code, said) == ((0, False) if old_reader else (1, True)), r


def test_sabotage_position_in_the_name(certified: Certified) -> None:
    mutate(certified.w.mp, g3, "replay", 'content_module("G3Cert", src)', 'f"G3Cert{len(seen)}"')
    r = certified.w.release()
    assert r.code == 0, r
    certified.put(FIRST)
    r = certified.w.release()
    assert (r.code, len(r.pathb)) == (0, 1 + len(CERTS)), r     # the new one and every one that sorts after it


def test_a_standalone_file_added_first_is_the_only_one_checked(certified: Certified) -> None:
    """Every file here defines `main`, so each is a unit of its own."""
    certified.verified()
    files = certified.w.project.host / "files"
    (files / "0.lean").write_text("import Own.A\n-- new\n", encoding="utf-8")
    r = certified.w.release()
    assert (r.code, r.recomputed) == (0, ({"0"}, {"0"})), r
    (files / "0.lean").unlink()
    (files / f"{sorted(FILES)[0]}.lean").rename(files / "z.lean")
    r = certified.w.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r


def shared_unit(w: World) -> None:
    """`p` defines a name of its own, so it joins the unit of the first file that defines `main`: first by content."""
    files = w.project.host / "files"
    (files / "p.lean").write_text("import Own.A\ndef p := 1\n", encoding="utf-8")
    r = w.release()
    assert (r.code, r.findings, len(r.units), len(r.pathb)) == (0, "", 1 + len(FILES), 4 + len(FILES)), r


def renamed(w: World) -> set[str]:
    """What is checked again after the file that comes first by path is renamed to come last."""
    files = w.project.host / "files"
    (files / f"{sorted(FILES)[0]}.lean").rename(files / "z.lean")
    r = w.release()
    assert r.code == 0, r
    return r.units | r.pathb


def test_a_unit_of_two_files_follows_their_content(plain: World) -> None:
    w = plain
    shared_unit(w)
    texts = {f: g3.content_module("G3File", t) for f, t in FILES.items()}
    host = min(texts, key=lambda f: texts[f])
    first = min(host, "p", key=lambda f: g3.content_module(
        "G3File", (w.project.host / "files" / f"{f}.lean").read_text(encoding="utf-8")))
    assert f"2 standalone files (files/{first}.lean …)" in w.release().notes
    assert renamed(w) == set()


def test_sabotage_files_in_path_order(plain: World) -> None:
    """Undone: the renamed file loses its partner to the file that is now first."""
    mutate(plain.mp, g3, "replay", "sorted(file_mods.items())", "list(file_mods.items())")
    shared_unit(plain)
    assert renamed(plain) != set()


def test_one_source_twice_is_checked_once_and_said_so(certified: Certified) -> None:
    certified.put(CERTS[0], "copy")
    files = certified.w.project.host / "files"
    shutil.copyfile(files / "a.lean", files / "a_copy.lean")
    r = certified.w.release()
    assert (r.code, r.findings, len(r.units), len(r.pathb)) == (0, "", 7, 9), r
    assert f"cert {CERTS[0]}.json: the same source as cert copy.json, checked once" in r.notes
    assert "files/a_copy.lean: the same source as files/a.lean, checked once" in r.notes


# ---------------------------------------------------------------------------------------- the forecast (tools/reuse_forecast.py)

def forecast(c: Certified) -> dict[str, tuple[object, object]]:
    """Item -> key and status, as tools/reuse_forecast.py announces them for the next run."""
    w = c.w
    w.project.fresh()
    w.mp.setattr(reuse_forecast, "CUSTODES", w.co)
    lg = declledger.open_ledger(w.store, w.co, declledger.checkpoints(w.store, w.co))
    rows = reuse_forecast.g3_rows(keycompat.G3Compat.build(g3, lg, w.store), w.project.host / "target.toml")
    return {f"{r['kind']} {r['item']}": (r["key"], r["status"]) for r in rows}


def announced_again(c: Certified) -> set[str]:
    """What the forecast says will be recomputed, the line for the file batches aside: it never knows them."""
    return {i for i, (_, status) in forecast(c).items() if status != keycompat.REUSED and "batches" not in i}


def test_the_forecast_uses_the_names_of_the_run(certified: Certified) -> None:
    """After a run nothing is announced as recomputed, and the keys are the recorded ones; after a certificate and a
    file that sort first are added, those two and no other."""
    certified.verified()
    rows = forecast(certified)
    assert announced_again(certified) == set()
    assert len(rows) == 2 + 2 * len(CERTS) + 3 + len(FILES)     # library, batches; certificates; path B
    certified.put(FIRST)
    new = "import Own.A\n-- new\n"
    (certified.w.project.host / "files" / "0.lean").write_text(new, encoding="utf-8")
    again = announced_again(certified)
    assert {i.split(": ")[0] for i in again} == {f"unit cert {FIRST}.json", f"path B cert {FIRST}.json",
                                                 "path B standalone files"}
    assert len(again) == 3 and f"path B standalone files: {g3.content_module('G3File', new)}" in again


@pytest.mark.parametrize("old,new", [
    ('g3.content_module("G3Cert", src)', 'f"G3Cert{len(seen)}"'),
    ('{g3.content_module("G3File", s): s for s in texts}', '{f"G3File{i}": s for i, s in enumerate(texts)}')],
    ids=["certificates", "files"])
def test_sabotage_position_in_the_forecast(old: str, new: str, certified: Certified) -> None:
    mutate(certified.w.mp, reuse_forecast, "g3_rows", old, new)
    certified.verified()
    assert announced_again(certified) != set()


# --------------------------------------------------------------------------- every input of the verdict is in the key

def lib(p: Project, m: str) -> Path:
    return p.host / LIB / (m.replace(".", "/") + ".olean")


def touch(f: Path) -> None:
    with open(f, "ab") as fh:
        fh.write(b"edited\n")


def other_code() -> str:
    return "another checking code"


Edit = Callable[[Project, pytest.MonkeyPatch, dict[str, object]], None]


def new_pins(p: Project, mp: pytest.MonkeyPatch, c: dict[str, object]) -> None:
    del c
    pins = p.host / "pins.toml"
    pins.write_text(g3.PINS.read_text(encoding="utf-8").replace('nanoda_bin = "', 'nanoda_bin = "0', 1), encoding="utf-8")
    mp.setattr(g3, "_PIN_FILE", [pins])


INPUTS: dict[str, Edit] = {
    "another certificate": lambda p, mp, c: c.update(stem="lp_infeasible"),
    "the heartbeat limit": lambda p, mp, c: c.update(limit=300000),
    "the import header": lambda p, mp, c: mp.setitem(
        emit.IMPORTS, "Q.lp_optimal", (*emit.IMPORTS["Q.lp_optimal"], "Custodes.Matrix.Rank")),
    "an imported module": lambda p, mp, c: touch(lib(p, "Custodes.Optimization.LP")),
    "a module imported in turn": lambda p, mp, c: touch(p.pkg / LIB / "Pkg" / "X.olean"),
    "the toolchain library": lambda p, mp, c: touch(p.tc / "lib" / "lean" / "Init" / "Core.olean"),
    "the pinned binaries": new_pins,
    "the allowed axioms": lambda p, mp, c: mp.setattr(g3, "ALLOWED_AXIOMS", ALLOWED_AXIOMS | {"new"}),
    "the kernel policy": lambda p, mp, c: mp.setattr(g3, "NANODA_POLICY", {**g3.NANODA_POLICY, "new": True}),
    "the checking code": lambda p, mp, c: mp.setattr(g3, "_code_hash", other_code)}


def both_keys(p: Project, c: dict[str, object]) -> tuple[str, str]:
    limit = c.get("limit")
    assert limit is None or isinstance(limit, int)
    src, _ = emit.emit(json.loads((BUNDLED / f"{c['stem']}.json").read_text(encoding="utf-8")), max_heartbeats=limit)
    mod = g3.content_module("G3Cert", src)
    p.fresh()
    return g3.unit_key("c", p.host, [mod], {mod: src}), g3.pathb_keys(p.host, [mod], {mod: src})[mod]


@pytest.mark.parametrize("name", INPUTS)
def test_each_input_of_a_certificate_rekeys_it(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    header_modules(p)
    c: dict[str, object] = {"stem": "lp_optimal"}
    before = both_keys(p, c)
    assert both_keys(p, c) == before
    touch(lib(p, "Other"))                                      # no input: imported by nothing
    touch(lib(p, "Custodes.Matrix.Rank"))                       # nor this one: another spec's module
    assert both_keys(p, c) == before
    INPUTS[name](p, monkeypatch, c)
    after = both_keys(p, c)
    assert after[0] != before[0] and after[1] != before[1]


def test_the_name_is_the_whole_content() -> None:
    a, b = g3.content_module("G3Cert", "x\n"), g3.content_module("G3Cert", "x\n\n")
    assert a != b and len(a) == len("G3Cert_") + 64
    assert g3.content_module("G3File", "x\n") != a
