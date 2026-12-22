"""What a G3 key covers, on files on disk (v0.1.9 step K1: audit O1, R1 to R3), and the digest of the checking code.

Fake projects with a toolchain folder shaped as elan lays it out (lib/lean without sources beside bin/lean), a
package and own modules, read by the real olean_set and module_table. An edit to an .olean outside a unit's closure
must re-key nothing; an edit inside it, in the toolchain, or under a path B target's prefix must re-key; whatever
cannot be resolved must widen the key to every .olean, and so must a source that does not name the imports its
.olean was built with. Each rule has a sabotage that breaks it and is caught.

No Lean, no network."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import ast
import base64
import json
import re
import shutil
import subprocess
import sys
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import certbatch  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402
from tools.key_screen import fake_olean  # noqa: E402

LIB = ".lake/build/lib/lean"
CERT = {"G3Cert0": "import Own\ntheorem t : True := trivial\n"}
Keys = dict[str, str]


class Project:
    """Own -> Own.A -> Pkg.X (-> Lean.Meta) and Own.B; Other and Pkg.Y are imported by nothing."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, linked: bool = False) -> None:
        self.mp = monkeypatch
        self.host = tmp / "proj"
        self.tc = tmp / "elan" / "toolchains" / "v0"
        pkgs = tmp / "shared" if linked else self.host / ".lake" / "packages"
        self.pkg = pkgs / "pkg"
        (self.tc / "bin").mkdir(parents=True)
        (self.tc / "bin" / "lean").write_text("binary\n", encoding="utf-8")
        self.host.mkdir()
        (self.host / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
        for m, src in {"Own": "import Own.A\nimport Own.B\n", "Own/A": "import Pkg.X\n", "Own/B": "",
                       "Other": ""}.items():
            self.module(self.host, m, src)
        for m, src in {"Pkg/X": "import Lean.Meta\n", "Pkg/Y": ""}.items():
            self.module(self.pkg, m, src)
        for m in ("Init", "Init/Core", "Lean/Meta", "LakeMain"):
            self.olean(self.tc / "lib" / "lean" / f"{m}.olean")
        if linked:
            (self.host / ".lake" / "packages").symlink_to(pkgs, target_is_directory=True)
        lp = ":".join(str(d) for d in (self.host / ".lake" / "packages" / "pkg" / LIB, self.host / LIB,
                                       self.tc / "lib" / "lean"))

        def lean_path(host: Path, extra: Path | None) -> str:
            del host, extra
            return lp

        monkeypatch.setattr(g3, "lean_path", lean_path)
        self.fresh()

    @staticmethod
    def olean(p: Path, imports: Sequence[str] = ()) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fake_olean(imports, f"olean of {p.stem}\n"))

    def module(self, root: Path, m: str, src: str) -> None:
        """A module as a build leaves it: its .olean names the imports of `src` (one plain import a line)."""
        (root / f"{m}.lean").parent.mkdir(parents=True, exist_ok=True)
        (root / f"{m}.lean").write_text(src, encoding="utf-8")
        self.olean(root / LIB / f"{m}.olean", re.findall(r"^import (\S+)$", src, re.M))

    def fresh(self) -> None:
        """The next key reads the disk again, as the next run would."""
        for name in ("_OLEAN_SETS", "_MODULES", "_OLEANS", "_TOOLCHAIN"):
            self.mp.setattr(g3, name, {})

    def keys(self) -> Keys:
        """Every unit and path B key of the project: its library and one emitted certificate."""
        self.fresh()
        mods = ["Own", "Own.A", "Own.B"]
        out = {"unit library": g3.unit_key("l", self.host, mods, {}),
               "unit cert": g3.unit_key("c", self.host, ["G3Cert0"], CERT)}
        for name, ks in (("library", g3.pathb_keys(self.host, mods, {})),
                         ("cert", g3.pathb_keys(self.host, ["G3Cert0"], CERT))):
            out |= {f"path B {name} {m}": k for m, k in ks.items()}
        return out

    def changed(self, edit: Path) -> set[str]:
        """The keys that differ after one more line in `edit`."""
        before = self.keys()
        with open(edit, "a", encoding="utf-8") as fh:
            fh.write("edited\n")
        after = self.keys()
        return {k for k in before if before[k] != after[k]}


ALL = {"unit library", "unit cert", "path B library Own", "path B library Own.A", "path B library Own.B",
       "path B cert G3Cert0"}


# ------------------------------------------------------------------------------------------------ O1

def test_unrelated_olean_rekeys_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    assert set(p.keys()) == ALL
    clo = g3.import_closure(p.host, ["Own"])
    assert clo is not None and set(clo) == {"Own", "Own.A", "Own.B", "Pkg.X", "Lean.Meta"}
    assert p.changed(p.host / LIB / "Other.olean") == set()
    assert p.changed(p.pkg / LIB / "Pkg" / "Y.olean") == set()
    p.module(p.host, "New", "import Own\n")                    # a module added beside them
    before = p.keys()
    assert p.changed(p.host / LIB / "New.olean") == set() and p.keys() == before


def test_edit_in_the_closure_rekeys_its_dependents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    assert p.changed(p.pkg / LIB / "Pkg" / "X.olean") == ALL - {"path B library Own.B"}
    assert p.changed(p.host / LIB / "Own" / "B.olean") == ALL - {"path B library Own.A"}


def test_sabotage_every_olean_in_the_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    mutate(monkeypatch, g3, "_content_of", "clo = import_closure(host, roots)", "clo = None")
    assert p.changed(p.host / LIB / "Other.olean") == ALL


def test_sabotage_toolchain_not_recognized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The defect O1 itself: with the toolchain unknown its sources are not found, and every key falls back."""
    p = Project(tmp_path, monkeypatch)

    def never(d: Path) -> bool:
        del d
        return False

    monkeypatch.setattr(g3, "_is_toolchain", never)
    assert p.changed(p.host / LIB / "Other.olean") == ALL - {"path B library Own.B"}


# ------------------------------------------------------------------------------- what cannot be resolved widens

def test_module_without_source_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    (p.pkg / "Pkg" / "X.lean").unlink()
    assert g3.import_closure(p.host, ["Own"]) is None
    assert p.changed(p.host / LIB / "Other.olean") == ALL - {"path B library Own.B"}


def test_sabotage_unresolved_source_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    (p.pkg / "Pkg" / "X.lean").unlink()
    mutate(monkeypatch, g3, "import_closure", "if src is None:\n            return None",
           "if src is None:\n            continue")
    assert p.changed(p.host / LIB / "Other.olean") == set()    # the test above would fail


def test_import_without_olean_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    (p.pkg / LIB / "Pkg" / "X.olean").unlink()
    assert p.changed(p.host / LIB / "Other.olean") == ALL - {"path B library Own.B"}


def test_sabotage_missing_olean_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    (p.pkg / LIB / "Pkg" / "X.olean").unlink()
    mutate(monkeypatch, g3, "import_closure", "if m not in files:\n            return None",
           "if m not in files:\n            continue")
    assert p.changed(p.host / LIB / "Other.olean") == set()    # the test above would fail


def test_packages_behind_a_symlink_are_in_the_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch, linked=True)
    assert p.changed(p.pkg / LIB / "Pkg" / "X.olean") == ALL - {"path B library Own.B"}
    assert p.changed(p.host / LIB / "Other.olean") == set()


def test_sabotage_symlinked_packages_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The table as it was read before: files compared with the resolved folder, so linked packages vanish."""
    p = Project(tmp_path, monkeypatch, linked=True)
    mutate(monkeypatch, g3, "module_table", "p.is_relative_to(d)", "p.is_relative_to(dr)")
    mutate(monkeypatch, g3, "import_closure", "if m not in files:\n            return None",
           "if m not in files:\n            continue")
    assert p.changed(p.pkg / LIB / "Pkg" / "X.olean") == set()  # the test above would fail


# --------------------------------------------------------------------------------- R3: the toolchain's library

@pytest.mark.parametrize("rel", ["Init.olean", "Init/Core.olean", "Lean/Meta.olean", "LakeMain.olean",
                                 "Init.olean.private"])
def test_toolchain_edit_rekeys_everything(rel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    f = p.tc / "lib" / "lean" / rel
    f.touch()
    assert p.changed(f) == ALL


def test_sabotage_toolchain_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    mutate(monkeypatch, g3, "_content_of", "for m in sorted(files) if m in core or m.split(\".\")[0] in CORE]",
           "for m in sorted(files) if False]")
    assert p.changed(p.tc / "lib" / "lean" / "Init.olean") == set()   # the test above would fail


def test_package_module_named_like_the_toolchain_is_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the toolchain's own folder ends the walk, not a name: a package's Lean.Extra has its imports read."""
    p = Project(tmp_path, monkeypatch)
    p.module(p.pkg, "Lean/Extra", "import Pkg.Y\n")
    p.module(p.pkg, "Pkg/X", "import Lean.Extra\n")
    assert p.changed(p.pkg / LIB / "Pkg" / "Y.olean") == ALL - {"path B library Own.B"}


# --------------------------------------------------------------------- R2: .olean files a path B target prefixes

def test_orphan_under_the_prefix_rekeys_path_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/A/Old", "")                          # on disk, imported by nothing, not in the unit
    assert p.changed(p.host / LIB / "Own" / "A" / "Old.olean") == {"path B library Own", "path B library Own.A"}


def test_orphan_without_source_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale .olean whose source is gone: leanchecker replays it, and what it imports is unknown."""
    p = Project(tmp_path, monkeypatch)
    p.olean(p.host / LIB / "Own" / "A" / "Old.olean")
    want = {"path B library Own", "path B library Own.A"}
    assert p.changed(p.host / LIB / "Own" / "A" / "Old.olean") == want
    assert p.changed(p.host / LIB / "Other.olean") == want


def test_sabotage_orphan_not_keyed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/A/Old", "")
    mutate(monkeypatch, g3, "pathb_keys", "for x in (*mods, *files) if", "for x in mods if")
    assert p.changed(p.host / LIB / "Own" / "A" / "Old.olean") == set()   # the test above would fail


# ------------------------------------------------------------------------------------ R1: reading a header

HEADERS: list[tuple[str, list[str]]] = [("/- a /- b -/ c -/\nimport Pkg.X\n", ["Pkg.X"]), ("-- a /- b\nimport Pkg.X\n", ["Pkg.X"]),
           ("/- a -- b -/ import Pkg.X\n", ["Pkg.X"]), ("import\n  Pkg.X\nimport Pkg.Y\n", ["Pkg.X", "Pkg.Y"]),
           ("module import Pkg.X\n", ["Pkg.X"]), ("public\nmeta import all Pkg.X -- c\n", ["Pkg.X"]),
           ("prelude\nimport Pkg.X import Pkg.Y\n", ["Pkg.X", "Pkg.Y"]), ("import «Pkg».X/- c -/\n", ["Pkg.X"]),
           ("import Pkg.X\n\n/-- doc -/\ntheorem import_ : True := trivial\nimport Pkg.Y\n", ["Pkg.X"]),
           ("/- never closed\nimport Pkg.X\n", [certbatch.UNREAD]), ("", []),
           ("import all\n  Pkg.X\n/- a\n-/ import Pkg.Y theorem\n", ["Pkg.X", "Pkg.Y", "theorem"])]


@pytest.mark.parametrize("text,mods", HEADERS, ids=range(len(HEADERS)))
def test_header_imports(text: str, mods: list[str]) -> None:
    assert certbatch.imports_in(text) == mods


def test_nested_comment_header_edit_rekeys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    (p.host / "Own" / "A.lean").write_text(HEADERS[0][0], encoding="utf-8")
    assert p.changed(p.pkg / LIB / "Pkg" / "X.olean") == ALL - {"path B library Own.B"}


def cert_rekeys(p: Project, src: str, olean: Path) -> bool:
    """Whether an edit of `olean` changes the unit key of a certificate with source `src` (no .olean of its own)."""
    keys: list[str] = []
    for _ in range(2):
        p.fresh()
        keys.append(g3.unit_key("c", p.host, ["G3Cert0"], {"G3Cert0": src}))
        olean.write_bytes(olean.read_bytes() + b"edited\n")
    return keys[0] != keys[1]


def test_sabotage_comments_do_not_nest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On an emitted source, whose header is all there is to read its imports from."""
    p = Project(tmp_path, monkeypatch)
    f = p.pkg / LIB / "Pkg" / "X.olean"
    assert cert_rekeys(p, HEADERS[0][0], f)
    mutate(monkeypatch, certbatch, "header_tokens", "depth += 1 if", "depth += 0 if")
    assert not cert_rekeys(p, HEADERS[0][0], f)


# `lean --deps-json` of 4.35 reads Pkg.X, or a name that begins with it, from each of these; the compiler accepts the
# first two at least.
GLUED: list[tuple[str, list[str]]] = [("import Pkg.X@[simp] theorem own : True := px\n", ["Pkg.X", certbatch.UNREAD]),
         ("import Pkg.X#print px\n", ["Pkg.X", certbatch.UNREAD]), ("import«Pkg».X\n", [certbatch.UNREAD]),
         ("importPkg.X\n", [certbatch.UNREAD]), ("import Pkg.Y\nimportPkg.X\n", ["Pkg.Y", certbatch.UNREAD]),
         ("module\npublicimport Pkg.X\n", [certbatch.UNREAD]),
         ("module\nimport allPkg.X\n", ["allPkg.X", certbatch.UNREAD]),
         ("import Pkg.X.\n", ["Pkg.X", certbatch.UNREAD]),
         ("module\nimport all meta import Pkg.X\n", [certbatch.UNREAD, "Pkg.X"]),
         ("import Pkg.Y importPkg.X\n", ["Pkg.Y", "importPkg.X", certbatch.UNREAD]),
         ("module\nimport all«Pkg».X\n", ["all", certbatch.UNREAD]),
         ("import Pkg.X\u2118\n", ["Pkg.X", certbatch.UNREAD]),      # Lean's name goes on: Pkg.X with U+2118
         ("import Pkg.Y\npublic import«Pkg».X\n", ["Pkg.Y", certbatch.UNREAD])]


@pytest.mark.parametrize("text,mods", GLUED, ids=range(len(GLUED)))
def test_import_not_read_whole(text: str, mods: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V3, finding 1: nothing need stand between an import and what follows it. Such a source widens the key."""
    assert certbatch.imports_in(text) == mods
    p = Project(tmp_path, monkeypatch)
    assert cert_rekeys(p, text, p.pkg / LIB / "Pkg" / "X.olean")
    assert cert_rekeys(p, text, p.host / LIB / "Other.olean")
    (p.host / "Own" / "A.lean").write_text(text, encoding="utf-8")
    assert p.changed(p.pkg / LIB / "Pkg" / "X.olean") == ALL - {"path B library Own.B"}


def test_code_after_the_imports_is_not_an_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "import Pkg.X @[simp] theorem a : True := px\nend_import@[simp]\n"
    assert certbatch.imports_in(text) == ["Pkg.X"]
    p = Project(tmp_path, monkeypatch)
    assert not cert_rekeys(p, text, p.host / LIB / "Other.olean")


def test_sabotage_unread_import_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    f = p.pkg / LIB / "Pkg" / "X.olean"
    mutate(monkeypatch, certbatch, "word_imports", "mods.append(UNREAD)\n    return mods", "pass\n    return mods")
    assert not cert_rekeys(p, GLUED[2][0], f)                   # the test above would fail


# V3b: Lean 4.35 compiles each of these and reads the import. After an opening `/-` it steps over one character, so
# the `/` of a second `/-` there opens nothing; `/--` and `/-!` are words of their own, no comments.
SLASHED = ["/-/-/ import Pkg.X\n", "/-/- Copyright -/\nimport Pkg.X\n", "/-/-- x -/\nimport Pkg.X\n",
           "/-/ x -/\nimport Pkg.X\n", "/- a /-/ b -/ -/\nimport Pkg.X\n", "/---/\nimport Pkg.X\n"]


@pytest.mark.parametrize("text", SLASHED, ids=range(len(SLASHED)))
def test_character_after_an_opening_comment(text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert certbatch.word_imports(text) == ["Pkg.X"]
    p = Project(tmp_path, monkeypatch)
    assert cert_rekeys(p, text, p.pkg / LIB / "Pkg" / "X.olean")


def test_an_import_quoted_in_a_comment_does_not_widen_a_library_key(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The shape of Mathlib/Tactic/Linter/Header.lean: the older reader ends the outer comment at the inner one's end.
    The .olean of a library module settles it; a standalone source has none, so there the doubt widens the key."""
    text = "/- a /- b -/\nimport Pkg.Y\n-/\nimport Pkg.X\n"
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/A", "import Pkg.X\n")
    (p.host / "Own" / "A.lean").write_text(text, encoding="utf-8")
    assert p.changed(p.host / LIB / "Other.olean") == set()
    assert certbatch.imports_in(text) == ["Pkg.X", certbatch.UNREAD]


def test_sabotage_no_step_after_an_opening_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, certbatch, "header_tokens", 'i + 2 if text[i + 2:i + 3] in ("", "-", "!") else i + 3', "i + 2")
    assert [certbatch.word_imports(t) for t in SLASHED[:3]] == [[certbatch.UNREAD]] * 3     # the test above would fail


def test_the_older_reader_widens_what_the_newer_misses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the fault in the newer reader, the second opinion keeps the key wide; without it the edit hides."""
    p = Project(tmp_path, monkeypatch)
    f = p.pkg / LIB / "Pkg" / "X.olean"
    text = "import Pkg.X\n"

    def reads_nothing(text: str) -> list[str]:
        del text
        return []

    monkeypatch.setattr(certbatch, "word_imports", reads_nothing)
    assert certbatch.imports_in(text) == [certbatch.UNREAD]
    assert cert_rekeys(p, text, f)
    mutate(monkeypatch, certbatch, "imports_in", "set(line_imports(text)) <= set(mods)", "True")
    assert not cert_rekeys(p, text, f)


@pytest.mark.parametrize("text", ["/- never closed\nimport Pkg.X\n", "import Pkg.Y\n/- never closed\n",
                                  "»\nimport Pkg.X\n"], ids=range(3))
def test_text_that_cannot_be_split_widens(text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert certbatch.word_imports(text)[-1] == certbatch.UNREAD
    p = Project(tmp_path, monkeypatch)
    assert cert_rekeys(p, text, p.host / LIB / "Other.olean")


# ----------------------------------------------------------- the imports are the .olean's, not the source's (V3, 2)

def test_source_newer_than_its_olean_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Own.B was built with `import Other` and its source edited since: Lean still loads Other."""
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/B", "import Other\n")
    (p.host / "Own" / "B.lean").write_text("", encoding="utf-8")
    assert p.changed(p.host / LIB / "Other.olean") == ALL - {"path B library Own.A"}
    p.module(p.host, "Own/B", "")
    (p.host / "Own" / "B.lean").write_text("import Other\n", encoding="utf-8")      # the other way round
    assert p.changed(p.pkg / LIB / "Pkg" / "Y.olean") == ALL - {"path B library Own.A"}


def test_leftover_under_the_prefix_with_a_newer_source_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/A/Old", "import Other\n")
    (p.host / "Own" / "A" / "Old.lean").write_text("", encoding="utf-8")
    assert p.changed(p.host / LIB / "Other.olean") == {"path B library Own", "path B library Own.A"}


def test_another_file_of_that_name_at_the_package_root_widens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    p.module(p.pkg, "Pkg/X", "import Pkg.Y\n")                 # its real source is in another source folder
    (p.pkg / "Pkg" / "X.lean").write_text("-- not the source\n", encoding="utf-8")
    assert p.changed(p.pkg / LIB / "Pkg" / "Y.olean") == ALL - {"path B library Own.B"}


def test_sabotage_imports_read_from_the_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    p.module(p.host, "Own/B", "import Other\n")
    (p.host / "Own" / "B.lean").write_text("", encoding="utf-8")
    mutate(monkeypatch, g3, "import_closure", """if built is None or set(built) - {"Init"} != set(certbatch.imports_of(src)) - {"Init"}:
            return None
        stack.extend(d for d in built if""", "stack.extend(d for d in certbatch.imports_of(src) if")
    assert p.changed(p.host / LIB / "Other.olean") == set()     # the first test above would fail


BAD_OLEANS: list[Callable[[bytes], bytes]] = [
    lambda b: b"", lambda b: b[:60], lambda b: b[:-52], lambda b: b"xlean" + b[5:], lambda b: b[:5] + b"\x03" + b[6:],
    lambda b: b[:88] + bytes(8) + b[96:], lambda b: b[:88] + b"\xff" * 8 + b[96:], lambda b: b[:80] + bytes(8) + b[88:],
    lambda b: b.replace(b"Pkg\0", b"Pkg."), lambda b: b"olean of A\n"]


@pytest.mark.parametrize("damage", BAD_OLEANS, ids=range(len(BAD_OLEANS)))
def test_unreadable_olean_widens(damage: Callable[[bytes], bytes], tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    p = Project(tmp_path, monkeypatch)
    f = p.host / LIB / "Own" / "A.olean"
    f.write_bytes(damage(fake_olean(["Pkg.X"])))
    assert g3.olean_imports(f, "a") is None
    assert p.changed(p.host / LIB / "Other.olean") == ALL - {"path B library Own.B"}


# Written by Lean 4.35.0 from "prelude\nimport Init.Prelude\nimport Init.«Notation»\n": zlib, base 85.
REAL_OLEAN = ('c-qU)NlnaSVl>e+Hq|p=zztH9%#st+lFW@P4N@(VQcTl~ERD@gjf_$(QY;Ki(o8MV42+Tz(~=n&7^@Z=GB9MYKxhzPWMKHo3N;5tvp{Lj'
    'yv!1q9SRIgjEqor0@R!tX*`=x+>w)lnZp5<htcd%I-n>ur!*xMZcYbO{|YD_(-1KCkLCVYkh}!Yqzh1S21bM*LFRKp*_>$h_~n-*mSpDV'
    'A%_XFJsgY>x?x815B4+in_>1?Fk-dm8xxcbqd!2+iC{ztw{O_u0-rnM3yLz!5=&Ci-3haP1JwNVYu*7$#}3XU6hA(|<biC?1DN}mAas;a'
    'U6atYHT{I#<(!{ekeQQOgzhd4s5u@m`s-tvHEGvHVCHc_)pDVk>zkhvke%*YQG#Y(1=O4wP}=*9wA|Cxv!6lbnNC2(Vc}sW5t|?4lkNu7'
    '|AGnCfAQ(1+Y7FV<PmaDE)Mr_Fhk7IfYO`W`IcYg{uvC5Uq(cnqR^1^!^98))mOocNEgWQ33I30!Qi@=&KH)#+$jQ;hS9=MIwiHBC^Z?F'
    'KvIAqSelcH>|&6)8=&@FfYJraxt}ciJMk#YJsd2U?!lIxXTbc8R1R1GQ&#~r{mj5YJ0PhC0RS2Mt%?')


def test_olean_imports_reads_what_lean_writes(tmp_path: Path) -> None:
    f = tmp_path / "R.olean"
    f.write_bytes(zlib.decompress(base64.b85decode(REAL_OLEAN)))
    assert g3.olean_imports(f, "real") == ("Init.Prelude", "Init.Notation")
    f.write_bytes(fake_olean(["Init", "A.B.C", "Zʹ.«"]))
    assert g3.olean_imports(f, "fake") == ("Init", "A.B.C", "Zʹ.«")


# ----------------------------------------------------------------- the code digest and the Python version

def digest_script() -> str:
    """A program for any Python 3: code_digest and its helpers, taken from g3_replay by name."""
    text = (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")
    want = ("_strip_docstrings", "_canon", "_joined", "code_digest")
    parts = [ast.get_source_segment(text, st) or "" for st in ast.parse(text).body
             if isinstance(st, ast.FunctionDef) and st.name in want]
    assert len(parts) == len(want)
    return ("from __future__ import annotations\nimport ast, hashlib, json, sys\nfrom typing import cast\n"
            + "\n\n".join(parts) + "\n\nprint(json.dumps([sys.version_info[1], ast.dump(ast.parse('f(x)')), "
            "[code_digest(p, open(p, encoding='utf-8').read()) for p in sys.argv[1:]]]))\n")


def other_pythons() -> list[str]:
    found = [shutil.which(f"python3.{n}") for n in range(11, 16) if n != sys.version_info[1]]
    return [f for f in found if f is not None]


SYNTAX = '''"""doc"""
type_ = 1
def f(a, /, b=None, *c, d: int = 2, **e) -> None:
    "doc"
    match a:
        case None | True | 1.5 | -1j: return b"x\\xff", ..., {**e, 1: f"{a!r:>{b}}" f"lit{{}}" "tail\\u0378"}
class C(int): x: int
async def g(): return [y async for y in g() if y]
'''


def test_code_digest_is_the_same_under_every_python(tmp_path: Path) -> None:
    pythons = other_pythons()
    if not pythons:
        pytest.skip("only one Python version is installed")
    (tmp_path / "d.py").write_text(digest_script(), encoding="utf-8")
    (tmp_path / "syntax.py").write_text(SYNTAX, encoding="utf-8")
    files = [str(tmp_path / "syntax.py"), *(str(REPO / f) for f in (
        "gates/g3_replay.py", "gates/common.py", "python/custodes_cert/declcert.py",
        "python/custodes_cert/declledger.py"))]
    here = [g3.code_digest(f, Path(f).read_text(encoding="utf-8")) for f in files]
    for py in pythons:
        r = subprocess.run([py, "-I", str(tmp_path / "d.py"), *files], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout)[2] == here, py


PAIRS = [("x = 1", "x = 1.0"), ("x = 1", "x = True"), ("x = 'a'", "x = b'a'"), ("x = None", "x = ''"),
         ("def f(): return", "def f(): return None"), ("def f(*, a): pass", "def f(*, a=None): pass"),
         ("x = {**a}", "x = {None: a}"), ("x = f'{a}b'", "x = f'{a}' f'{b}'"), ("x = f'{a!r}'", "x = f'{a!s}'"),
         ("a = b", "a: b"), ("x = a and b", "x = a or b"), ("x = '1'", "x = 1"),
         ("x = '1'", "x = 31"), ("x = a[b:]", "x = a[:b]"), ("from . import a", "from .. import a"),
         ("async def f(): pass", "def f(): pass"), ("match a:\n case None: pass", "match a:\n case True: pass")]


@pytest.mark.parametrize("a,b", PAIRS)
def test_code_digest_tells_programs_apart(a: str, b: str) -> None:
    assert g3.code_digest("a.py", a) != g3.code_digest("a.py", b)


def test_code_digest_ignores_only_spelling() -> None:
    d: Callable[[str], str] = lambda s: g3.code_digest("a.py", s)
    assert d("x = f'a' 'b' f'{c}'") == d("x = f'ab{c}'") and d("x = 1  # c") == d("x=1")


def test_sabotage_digest_of_the_dump_text(tmp_path: Path) -> None:
    """The digest as it was, over ast.dump's text: some installed version must disagree, or the equality test above
    compares versions that could not show the defect."""
    old = [p for p in other_pythons() if int(p.rsplit(".", 1)[1]) < 13]
    here: int = sys.version_info[1]
    if not old or here < 13:
        pytest.skip("needs one Python before 3.13 and one from 3.13 on (ast.dump changed there)")
    script = digest_script().replace('json.dumps(_canon(tree), separators=(",", ":"))',
                                     "ast.dump(tree, annotate_fields=False)")
    assert "ast.dump(tree" in script
    (tmp_path / "d.py").write_text(script, encoding="utf-8")
    f = str(REPO / "gates" / "common.py")
    got = {subprocess.run([py, "-I", str(tmp_path / "d.py"), f], capture_output=True, text=True, timeout=120,
                          check=True).stdout.split("[")[-1] for py in (old[0], sys.executable)}
    assert len(got) == 2


def test_sabotage_digest_blind_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = "def f(*, a, b=1): pass", "def f(*, a=1, b): pass"
    assert g3.code_digest("a.py", a) != g3.code_digest("a.py", b)
    mutate(monkeypatch, g3, "_canon", "for v in cast(list[object], value)]",
           "for v in cast(list[object], value) if v is not None]")
    assert g3.code_digest("a.py", a) == g3.code_digest("a.py", b)
