"""Where the watched words stand in a Lean source (gates/lean_text.py, shared by G1 and G2), and the refusal of empty inputs
in G1, G2 and G4 (v0.1.9.1, repairs 12 and 13 of its plan).

The rule under test: the unchanged text is searched for the words, and a file without one is clean; of every other file Lean
says where each word stands; what Lean does not place for certain in a comment or a literal is code; and where Lean cannot
read the file, the gate refuses it. fixtures/lean_text/texts.json holds the hostile texts of the four rounds of this repair,
each with Lean 4.35's answer (`lean`: it accepts the text, with the word as code) and the earlier versions of the reader that
hid the word (`hidden_by`)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import common, g1_tokens as g1, g2_axioms as g2, g4_registry as g4, lean_text  # noqa: E402
from gates.lean_text import Answer, Found, Hit  # noqa: E402

HOST = REPO / "lean"
needs_lean = pytest.mark.skipif(not (common.ELAN_BIN / "lake").exists(), reason="no Lean toolchain (elan)")
needs_mathlib = pytest.mark.skipif(not (HOST / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean").is_file(),
                                   reason="Mathlib is not built under lean/.lake/packages")
needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed")
TEXTS: dict[str, common.Table] = {x["id"]: x for x in json.loads(
    (REPO / "tests/fixtures/lean_text/texts.json").read_text(encoding="utf-8"))}
LIMIT = ("maxHeartbeats", "unlock_limits")
# source -> the forbidden tokens G1 must see in it
SEEN: dict[str, tuple[str, list[str]]] = {
    "escaped quote as a character": ("def c := '\\\"'\ntheorem t : False := sorry\ndef d := \"\"", ["sorry"]),
    "plain quote as a character": ("def c := '\"'\ntheorem t : False := sorry", ["sorry"]),
    "backslash as a character": ("def c := '\\\\'\ndef s := \"x\"\naxiom a : False", ["axiom"]),
    "character by its number": ("def c := ['\\x22', '\\u0022', '\"']\naxiom a : False", ["axiom"]),
    "raw string that ends in a backslash": ("def s := r\"\\\"\naxiom a : False\ndef e := \"\"", ["axiom"]),
    "raw string with a quote inside": ("def s := r#\"a\" sorry \"#\naxiom a : False", ["axiom"]),
    "a name that ends in r": ("def x := bar\"\\\" axiom\"\nunsafe def y := 1", ["unsafe"]),
    "a field named r": ("def x := a.r\"\\\" axiom\"\nunsafe def y := 1", ["unsafe"]),
    "a quoted name's part before r": ("def x := `r\"\\\" axiom\"\nunsafe def y := 1", ["unsafe"]),
    "primes in names": ("theorem a' (h' : 1 = 1) : f'' = \"'\" := sorry", ["sorry"]),
    "image under a function": ("example : f '' s = \"axiom\" := sorry", ["sorry"]),
    "comment inside a string": ("def s := \"/-\"\naxiom a : False\ndef e := \"-/\"", ["axiom"]),
    "string inside a comment": ("/- \" -/ axiom a : False -- \"", ["axiom"]),
    "nested comment": ("/- a /- b -/ sorry -/ axiom a : False", ["axiom"]),
    "a comment that opens with a slash": ("/-/- x -/ axiom a : False", ["axiom"]),
    "a doc comment that starts with a line comment": ("/-- -- -/ \"\n-/ axiom a : False --\"", ["axiom"]),
    "a module comment that starts with one": ("/-! -- -/ \"\n-/ axiom a : False --\"", ["axiom"]),
    "a doc comment that starts with a slash": ("/--/ \" -/ axiom a : False --\"", ["axiom"]),
    "a subtype with a minus": ("def x := { n : Int //-1 < n } axiom a : False", ["axiom"]),
    "an arrow with a minus": ("def y := do { let x <--1; return x } axiom a : False", ["axiom"]),
    "a preimage before a quote": ("def s := f ⁻¹' '\"' axiom a : False --\"", ["axiom"]),
    "code in an interpolated string": ("def s := s!\"a {(sorry : Nat)} b\"", ["sorry"]),
    "a string inside the code of one": ("def s := s!\"a {f \"}\" sorry} axiom\"", ["sorry"]),
    "comment marks beside its code": ("def s := m!\"-- {f \"--\" (sorry : Nat)}\"", ["sorry"]),
    "braces inside its code": ("def s := f!\"{ ({ a := 1 } : A).a } axiom {sorry}\"", ["sorry"]),
    "an escaped brace": ("def s := s!\"\\{ sorry }\" ++ s!\"{x}\"\naxiom a : False", ["axiom"]),
    "throwError": ("def e : M Unit := throwError \"a {f \"--\" sorry} axiom\"", ["sorry"]),
    "trace": ("def e : M Unit := trace[Meta.a] \"a {f \"--\" sorry} axiom\"", ["sorry"]),
    "a string some other command may interpolate": ("my_log \"a {sorry} axiom\"", ["sorry"]),
    "the same with a string inside": ("my_log \"a {f \"x\" sorry} axiom\"", ["sorry"]),
    "an option name in quotes": ("set_option debug.«skipKernelTC» true in", ["skipKernelTC"]),
    "an attribute name in quotes": ("@[«implemented_by» f] def g := 1", ["implemented_by"]),
    # the second round (v0.1.9.1): Lean 4.35 accepts each of these texts, or one with the names it needs declared
    "a character right after #eval": ("#eval'\"' axiom a : False --\"", ["axiom"]),
    "a character right after #check": ("#check'\"' theorem t : False := sorry --\"", ["sorry"]),
    "a raw string right after #eval": ("#evalr\"\\\" axiom a : False --\"", ["axiom"]),
    "one with marks after #eval": ("#evalr#\"\\\"# axiom a : False --\"", ["axiom"]),
    "throwErrorAt, a term of more than one token": ("throwErrorAt x[0]! \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "throwErrorAt, a term in parentheses": ("throwErrorAt (x) \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "throwNamedError": ("throwNamedError lean.x \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "logNamedWarning": ("logNamedWarning lean.x \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "logNamedErrorAt": ("logNamedErrorAt x[0]! lean.x \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "aesop_trace!": ("aesop_trace![debug] \"a {\"--\"} b\" axiom a : False", ["axiom"]),
    "a prime of a symbol before a character": ("def y := x[0]''\\\"' axiom a : False --\"", ["axiom"]),
    "a macro of the project": ("foo (1) \"a {\n\"/-\"} b\" axiom a : False", ["axiom"]),
    "a string that stays open over lines": ("throwErrorAt (x) \"a {\"/-\"} b\"\n\naxiom a : False -- -/", ["axiom"]),
    "a command with no space before the next": ("#whereaxiom a : False", ["axiom"]),
    "a number with no space before the next": ("def x := 1axiom a : False", ["axiom"]),
    "a binary number": ("def x := 0b1axiom a : False", ["axiom"]),
    "a hexadecimal number before a raw string": ("infixl:0x32r\"\\\" => f axiom a : False --\"", ["axiom"]),
    "a quoted name of two words right after": ("axiom«a b» : False", ["axiom"]),
    "a letter-like symbol after a word": ("postfix:max \"²\" => id\ntheorem t : False := sorry²", ["sorry"]),
    "a symbol of Mathlib that ends in a letter": ("def f := g →r\"\\\" axiom a : False --\"", ["axiom"]),
    "text in JSX": ("open ProofWidgets.Jsx\ndef d := <p>\"</p> axiom a : False --\"", ["axiom"]),
    "a symbol with a line mark": ("notation \"★--\" => 0\ndef d := ★-- axiom a : False", ["axiom"]),
    "a symbol with a block mark": ("notation \"★/-\" => 0\ndef d := ★/- axiom a : False -- -/", ["axiom"]),
    "a symbol with a quote": ("notation \"★\\\"\" => 0\ndef d := ★\" axiom a : False --\"", ["axiom"]),
    "the same written as a raw string": ("notation r#\"★\"\"# => 0\ndef d := ★\" axiom a : False --\"", ["axiom"]),
    "the same written by numbers": ("notation \"\\u2605\\x22\" => 0\ndef d := ★\" axiom a : False --\"", ["axiom"]),
    "a symbol that begins a quoted name": ("notation \"★«\" => 0\ndef d := ★« axiom a : False --»", ["axiom"]),
    "a symbol with a brace": ("notation \"★{\" => 0\ndef d := s!\"{★{} {\"--\"}\" axiom a : False", ["axiom"]),
    "a symbol that begins as a name": ("notation \"foo--\" => 0\ndef d := foo-- axiom a : False", ["axiom"]),
    "a symbol that ends in letters": ("notation \"★ab\" => 0\ndef d := ★abaxiom a : False", ["axiom"]),
    "nothing": ("def «sorry, not a word» := \"sorry\" -- axiom\n/-- unsafe -/", []),
}


@pytest.fixture(autouse=True)
def _nothing_signed_by_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_COLD", "1")
    monkeypatch.setenv("CUSTODES_RECEIPT_WRITE", "0")


def as_code(path: Path, text: str, hits: list[Hit], host: Path) -> Answer:
    """Stands for Lean where the rule after it is tested: every place is code, and a number after a name is its value."""
    after = [re.match(r"\s+([0-9]\w*)", text.encode()[h.stop:].decode()) for h in hits]
    return Answer([{"at": [h.start, h.stop], "is": "code"} | ({"value": m[1]} if m else {}) for h, m in zip(hits, after)])


def never(path: Path, text: str, hits: list[Hit], host: Path) -> Answer:
    raise AssertionError(f"Lean was asked about {path}")


# ------------------------------------------------------------------------------------------------- the raw search

@pytest.mark.parametrize("case", SEEN)
def test_a_word_in_the_text_is_always_a_hit(case: str) -> None:
    src, want = SEEN[case]
    assert set(want) <= {h.word for h in lean_text.raw_hits(src)}


@pytest.mark.parametrize("ident", TEXTS)
def test_no_hostile_text_passes_without_lean(ident: str) -> None:
    x = TEXTS[ident]
    words = LIMIT if x["word"] == "limit" else (x["word"],)
    assert any(h.word in words for h in lean_text.raw_hits(x["text"]))
    read = lean_text.read_all({Path("A.lean"): x["text"]}, words, None)[Path("A.lean")]
    assert read.asked and read.refused and read.found


def test_the_places_are_bytes_and_lines_of_the_text() -> None:
    text = "-- α ∀ sorry\n\n  no_sorry «axiom»\ndef é := ˢᵒʳʳʸ -- ａｘｉｏｍ\n"
    hits = lean_text.raw_hits(text)
    assert [(h.word, h.line, text.encode()[h.start:h.stop].decode()) for h in hits] == [
        ("sorry", 1, "sorry"), ("sorry", 3, "sorry"), ("axiom", 3, "axiom"), ("sorry", 4, "ˢᵒʳʳʸ"), ("axiom", 4, "ａｘｉｏｍ")]
    assert lean_text.raw_hits("axiomaxHeartbeats")[1] == Hit("maxHeartbeats", 1, 4, 17)      # two words share a letter


def test_every_word_of_the_gates_is_watched() -> None:
    assert {*g1.FORBIDDEN, *lean_text.LIMITS} == set(lean_text.WATCHED)


def test_only_a_file_with_a_word_of_the_gate_goes_to_lean() -> None:
    files = {Path("A.lean"): 'notation "★--" => 0\ndef s := "/-" ++ s!"{x}"\n', Path("B.lean"): "-- unlock_limits\n"}
    read = lean_text.read_all(files, g1.FORBIDDEN, HOST, never)
    assert not any(r.asked or r.refused or r.found for r in read.values())
    read = lean_text.read_all(files, lean_text.LIMITS, HOST, as_code)
    assert [r.asked for r in read.values()] == [False, True] and read[Path("B.lean")].found == [Found("unlock_limits", 1)]


# --------------------------------------------------------------------------------------------- the answer of Lean

@pytest.mark.parametrize(("place", "code"), [
    ({"is": "comment"}, False), ({"is": "literal"}, False), ({"is": "code"}, True), ({"is": "something else"}, True),
    ({"is": "code", "name": ["axiom"]}, True), ({"is": "code", "name": ["Lean", "axiom", "x"]}, True),
    ({"is": "code", "name": ["axioms"]}, False), ({"is": "code", "name": ["a", "no_axiom"]}, False), ({"is": "code", "name": []}, False)])
def test_what_is_not_placed_for_certain_is_code(place: common.Table, code: bool) -> None:
    read = lean_text.read_all({Path("A.lean"): "axiom"}, ["axiom"], HOST, lambda p, t, h, host: Answer([place]))[Path("A.lean")]
    assert read.found == ([Found("axiom", 1)] if code else []) and not read.refused


def test_a_place_without_an_answer_refuses() -> None:
    read = lean_text.read_all({Path("A.lean"): "axiom axiom"}, ["axiom"], HOST, lambda p, t, h, host: Answer([{"is": "comment"}]))
    assert read[Path("A.lean")].refused and len(read[Path("A.lean")].found) == 2


def test_a_project_that_switches_on_verso_comments_is_refused(tmp_path: Path) -> None:
    (tmp_path / "lakefile.toml").write_text('name = "x"\n', encoding="utf-8")
    files = {Path("P.lean"): "/-- axiom -/ def x := 1\n", Path("Q.lean"): "def x := 1\n"}
    assert not any(r.refused for r in lean_text.read_all(files, ["axiom"], tmp_path, as_code).values())
    (tmp_path / "lakefile.toml").write_text('name = "x"\n[leanOptions]\ndoc.verso = true\n', encoding="utf-8")
    assert [bool(r.refused) for r in lean_text.read_all(files, ["axiom"], tmp_path, never).values()] == [True, False]


def test_a_fragment_is_read_as_it_is_spliced() -> None:
    text = "-- axiom\n#eval show List Lean.Name from {{ROOTS}}\n"
    given: list[str] = []

    def lean(path: Path, text: str, hits: list[Hit], host: Path) -> Answer:
        given.append(text)
        return as_code(path, text, hits, host)
    for fragments in ([], [Path("a_body.lean")]):
        read = lean_text.read_all({Path("a_body.lean"): text}, ["axiom"], HOST, lean, fragments)
        assert read[Path("a_body.lean")].found == [Found("axiom", 1)]
    assert given == [text, "import Lean -- axiom\n#eval show List Lean.Name from []\n"]


# ------------------------------------------------------------------------------------------- no reading, no pass

HARD = 'notation "★--" => 0\ndef d := ★-- axiom a : False\nset_option maxHeartbeats 0\n'


class Done:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout, self.returncode, self.stderr = stdout, returncode, ""


@pytest.mark.parametrize(("answer", "says"), [
    (Done("", 1), "no output"), (Done("error: unknown module prefix 'A'", 1), "unknown module"), (Done(""), "no output"),
    (Done("PANIC at x"), "PANIC"), (FileNotFoundError("lake"), "did not start"), (subprocess.TimeoutExpired("lake", 1), "not done after"),
    ({"bytes": 3, "places": [], "modules": []}, "another text"), ({"bytes": len(HARD.encode()), "places": [], "modules": []}, "another text")],
    ids=["nothing", "imports", "nothing and exit 0", "panic", "no lake", "no time left", "another size", "no places"])
def test_where_lean_gives_no_reading_both_gates_refuse(answer: Done | Exception | common.Table, says: str, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def run_(*_a: object, env: dict[str, str], **_k: object) -> Done:
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, Done):
            return answer
        request = json.loads(Path(env["CUSTODES_PLACE_REQUEST"]).read_text(encoding="utf-8"))
        Path(request["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return Done("")
    (tmp_path / "M.lean").write_text(HARD, encoding="utf-8")
    (tmp_path / "target.toml").write_text(BASE, encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", run_)
    monkeypatch.setattr(sys, "argv", ["g1", "--target", str(tmp_path / "target.toml")])
    assert g1.gate() == 1
    out = capsys.readouterr().out
    assert "FAIL  G1: unreadable: M.lean: Lean did not read it" in out and says in out and "M.lean:2: forbidden token `axiom`" in out, out
    fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000, HOST)
    assert len(fails) == 1 and fails[0].startswith("heartbeats-unreadable: ") and says in fails[0]


# --------------------------------------------------------------------------------------------------- stored answers

@pytest.fixture
def signed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Signing with a throwaway key, a store of its own, and a project with one module, whose file is returned."""
    key, root = tmp_path / "battery", tmp_path / "checkout"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "b", "-f", str(key)], check=True, stdin=subprocess.DEVNULL)
    (root / "keys").mkdir(parents=True)
    pub = " ".join(key.with_name("battery.pub").read_text().split()[:2])
    (root / "keys" / "allowed_signers").write_text(f'battery@test namespaces="custodes.receipt/1" {pub}\n')
    monkeypatch.setattr(common, "CUSTODES", root)
    monkeypatch.setattr(common, "AUDIT_STORE", tmp_path / "store")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))
    monkeypatch.delenv("CUSTODES_COLD")
    monkeypatch.delenv("CUSTODES_RECEIPT_WRITE")
    (tmp_path / "host").mkdir()
    module = tmp_path / "host" / "A.olean"
    module.write_bytes(b"one")
    return module


def asker(module: Path, refused: str = "") -> tuple[list[str], Callable[[str], lean_text.Read]]:
    """A reader that notes each text Lean is asked about."""
    asked: list[str] = []

    def lean(path: Path, text: str, hits: list[Hit], host: Path) -> Answer:
        asked.append(text)
        return Answer(refused=refused) if refused else Answer(as_code(path, text, hits, host).places, [["A", module.name]])

    def read(text: str) -> lean_text.Read:
        return lean_text.read_all({Path("P.lean"): text}, ["axiom"], module.parent, lean)[Path("P.lean")]
    return asked, read


@needs_ssh
def test_an_unchanged_file_is_asked_about_once(signed: Path) -> None:
    asked, read = asker(signed)
    first = read("axiom a : False")
    assert read("axiom a : False") == first and first.found == [Found("axiom", 1)] and len(asked) == 1
    read("axiom a : False ")
    assert len(asked) == 2


@needs_ssh
@pytest.mark.parametrize("change", ["its bytes", "a new part", "gone", "the manifest", "the toolchain", "the list of modules"])
def test_a_changed_import_or_project_asks_again(change: str, signed: Path) -> None:
    asked, read = asker(signed)
    read("axiom a : False")
    match change:
        case "its bytes":
            signed.write_bytes(b"two")
        case "a new part":
            signed.with_name("A.olean.private").write_bytes(b"x")
        case "gone":
            signed.unlink()
        case "the manifest":
            signed.with_name("lake-manifest.json").write_text("{}")
        case "the toolchain":
            signed.with_name("lean-toolchain").write_text("x")
        case _:
            next(common.AUDIT_STORE.glob("leantext-modules-*")).write_text("[]")
    read("axiom a : False")
    assert len(asked) == 2


@needs_ssh
def test_a_refusal_is_not_stored(signed: Path) -> None:
    asked, read = asker(signed, "no time left")
    assert read("axiom a : False").refused and read("axiom a : False").refused and len(asked) == 2


@needs_ssh
def test_a_forged_answer_is_an_error(signed: Path) -> None:
    _, read = asker(signed)
    read("axiom a : False")
    p = next(common.AUDIT_STORE.glob("audit-*.json"))
    p.write_text(p.read_text(encoding="utf-8").replace('"code"', '"comment"'), encoding="utf-8")
    with pytest.raises(common.GateError, match="signature invalid"):
        read("axiom a : False")


@needs_ssh
@pytest.mark.parametrize(("name", "stored"), [("CUSTODES_COLD", True), ("CUSTODES_RECEIPT_WRITE", False)])
def test_a_cold_run_and_g0_ask_again(name: str, stored: bool, signed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "1" if name == "CUSTODES_COLD" else "0")
    asked, read = asker(signed)
    read("axiom a : False")
    read("axiom a : False")
    assert len(asked) == 2 and common.AUDIT_STORE.exists() == stored


# ------------------------------------------------------------------------------------------------------ Lean itself

@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_lean_sees_the_word_in_every_hostile_text() -> None:
    """Each text Lean accepts with the word as code has it seen. The others are refused, or the word is seen all the same,
    but for two, in which it does stand in a string."""
    files = {Path(re.sub(r"\W", "_", k) + ".lean"): x["text"] for k, x in TEXTS.items()}
    reads = lean_text.read_all(files, lean_text.WATCHED, HOST)
    hidden = [k for (k, x), r in zip(TEXTS.items(), reads.values())
              if not any(f.word in (LIMIT if x["word"] == "limit" else (x["word"],)) for f in r.found) or x["lean"] and r.refused]
    assert hidden == ["K2:own_prime2", "K2:dquote_r"] and not any(TEXTS[k]["lean"] for k in hidden)
    assert sum(x["lean"] for x in TEXTS.values()) == 161


HARMLESS = {
    "comments": "-- sorry\n/- axiom /- admit -/ unsafe -/\n/-- extern -/ def x := 1 -- native_decide\n/-! axiom -/\n/- sorry -/",
    "nothing else": "/- axiom -/",
    "a doc comment that begins with spaces": "/--" + " " * 250 + "-- axiom -/ sorry\n-/ def x := 1\n",
    "strings": 'def a := "axiom \\" sorry" ++ r#"unsafe " "# ++ "a\\\n   admit"\n',
    "interpolated": 'def a := s!"axiom {1 + 1} sorry \\{ admit {"unsafe"} extern"\n',
    "longer names": "theorem sorry_free : 1 = 1 := rfl\ndef «sorry, not a word» := 0\n#print axioms sorry_free\ndef my.axiomatic' := 1\n",
    "a symbol with a mark": 'notation "★--" => 0\ndef d := ★-- -- axiom\n',
    "after letters of more bytes": "/-- αβγ ⟨axiom⟩ -/ def é := 1 -- ∀ sorry\n",
}


@pytest.mark.lean_kernel
@needs_lean
def test_lean_places_comments_literals_and_longer_names() -> None:
    reads = lean_text.read_all({Path(f"{k}.lean"): x for k, x in HARMLESS.items()}, lean_text.WATCHED, HOST)
    assert {str(p): (r.refused, r.found) for p, r in reads.items() if r.refused or r.found} == {}


@pytest.mark.lean_kernel
@needs_lean
def test_lean_gives_the_number_of_a_limit() -> None:
    text = ("set_option maxHeartbeats 5000 in\ntheorem a : 1 = 1 := rfl\nset_option synthInstance.maxHeartbeats 60000\n"
            "theorem b : 1 = 1 := by set_option maxHeartbeats 700000 in rfl\ntheorem c : 1 = 1 := set_option maxHeartbeats 800000 in rfl\n"
            "set_option maxHeartbeats 0x100000\nunlock_limits\nset_option «maxHeartbeats» /- 9 -/ 100000\n"
            'syntax (name := other) "set_option " ident num num : command\nmacro_rules | `(other| set_option $_ $_ $_) => `(def z := 1)\n'
            "set_option maxHeartbeats 5 0\n")
    read = lean_text.read_all({Path("A.lean"): text}, lean_text.LIMITS, HOST)[Path("A.lean")]
    assert not read.refused and g2.limits_set(read.found) == ["5000", "60000", "700000", "800000", "?", "0", "100000", "?"], read


@pytest.mark.lean_kernel
@needs_lean
def test_the_gates_with_lean_as_the_reader(tmp_path: Path) -> None:
    """The line of a finding is right, words in comments and strings are none, and a file with an error is refused."""
    src = 'notation "★--" => 0\n/-- unsafe -/\ndef d := ★-- axiom a : False\ndef s := "sorry" -- admit\n'
    (tmp_path / "A.lean").write_bytes(src.replace("\n", "\r\n").encode())
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "findings=1 " in out and "A.lean:3: forbidden token `axiom`" in out and "1 of them with a word" in out, out
    (tmp_path / "A.lean").write_text(src.replace("axiom a : False", ""), encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 0, out
    (tmp_path / "A.lean").write_text("def d := nowhere -- axiom\n", encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "unreadable: A.lean" in out and "nowhere" in out and "A.lean:1: forbidden token `axiom`" in out, out


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_a_changed_symbol_of_an_import_is_noticed(signed: Path) -> None:
    """The same text, with a stored answer: `★--` is a symbol of the import first, and then `★` and the start of a comment."""
    host = signed.parent
    (host / "lean-toolchain").write_bytes((HOST / "lean-toolchain").read_bytes())
    (host / "lakefile.toml").write_text('name = "x"\n[[lean_lib]]\nname = "A"\n', encoding="utf-8")
    files = {host / "P.lean": "import A\ndef d := ★-- axiom a : False\n"}
    asked: list[Path] = []

    def lean(path: Path, text: str, hits: list[Hit], at: Path) -> Answer:
        asked.append(path)
        return lean_text.by_lean(path, text, hits, at)
    for symbol, found, times in (("★--", [Found("axiom", 2)], 1), ("★--", [Found("axiom", 2)], 1), ("★", [], 2)):
        (host / "A.lean").write_text(f'notation "{symbol}" => 0\n', encoding="utf-8")
        assert common.run(["lake", "build", "A"], host, 300).returncode == 0
        read = lean_text.read_all(files, ["axiom"], host, lean)[host / "P.lean"]
        assert not read.refused and read.found == found and len(asked) == times


@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_every_raised_or_lowered_letter_of_mathlib_counts_as_its_plain_one(tmp_path: Path) -> None:
    f = tmp_path / "T.lean"
    f.write_text("import Mathlib.Util.Superscript\nopen Mathlib.Tactic.Superscript\n#eval show IO Unit from do\n"
                 "  for m in [Mapping.superscript, Mapping.subscript] do\n    for (a, b) in m.toNormal do\n"
                 '      IO.println s!"T {a}{b}"\n', encoding="utf-8")
    r = common.run(["lake", "env", "lean", str(f)], HOST, 600)
    pairs = [x[2:] for x in r.stdout.splitlines() if x.startswith("T ")]
    assert r.returncode == 0 and len(pairs) > 100, r.stdout + r.stderr
    letters = {c for w in lean_text.WATCHED for c in w if c.isascii() and c.islower()}
    assert [p for p in pairs if p[1] in letters and unicodedata.normalize("NFKC", p[0]) != p[1]] == []


# ------------------------------------------------------------------------------------------------- limits (G2)

@pytest.mark.parametrize(("found", "want"), [
    (Found("maxHeartbeats", 1, "300000"), "300000"), (Found("maxHeartbeats", 1), "?"), (Found("maxHeartbeats", 1, "0x10"), "?"),
    (Found("maxHeartbeats", 1, "5_000"), "?"), (Found("unlock_limits", 1), "0"), (Found("count_heartbeats", 1), "0"),
    (Found("guard_min_heartbeats", 1), "0")])
def test_the_word_alone_is_a_limit(found: Found, want: str) -> None:
    assert g2.limits_set([found]) == [want]


@pytest.mark.parametrize("text", ["unlock_limits\n", "#count_heartbeats in\n", "#count_heartbeats! 3 in\n", "guard_min_heartbeats in\n", "#whereunlock_limits\n", "set_option maxHeartbeats 0theorem t : 1 = 1 := rfl\n",
                                  "set_option synthInstance.maxHeartbeats 400000 in\n", "set_option «maxHeartbeats» 0 in\n"])
def test_g2_sees_every_way_to_lift_the_limit_or_refuses(text: str, tmp_path: Path) -> None:
    (tmp_path / "M.lean").write_text(text, encoding="utf-8")
    for host, rule in ((HOST, "heartbeats-undeclared"), (None, "heartbeats-unreadable")):
        fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000, host, as_code)
        assert [x.split(":")[0] for x in fails] == [rule]


def test_a_value_that_cannot_be_read_is_not_declared_by_a_sidecar(tmp_path: Path) -> None:
    (tmp_path / "gen.py").write_text("# generator\n")
    (tmp_path / "M.meta.toml").write_text('generated_by = "gen.py"\nmax_heartbeats = 5\n')
    f = tmp_path / "M.lean"
    for text, want in (("set_option synthInstance.maxHeartbeats 5 in\n", []), ("set_option maxHeartbeats 0x5 in\n", ["heartbeats-mismatch"])):
        f.write_text(text)
        assert [x.split(":")[0] for x in g2.heartbeat_findings([f], tmp_path, 400000, HOST, as_code)[0]] == want


# a macro of the file or of an import that changes the number (v0.1.9.1): the text says 300000, and the limit in force is 0
SAYS = "set_option maxHeartbeats 300000"
IN_MACRO = "macro_rules | `(command| set_option $n:ident 300000 in $c) => `(command| set_option $n:ident 0 in $c)\n"
# a macro that sets 0, put on `set_option` for as long as one command of the file's own runs
ZERO = ("import Lean\nopen Lean\ndef f : Macro\n  | `(command| set_option $n:ident 300000) => `(command| set_option $n:ident 0)\n"
        "  | _ => Macro.throwUnsupported\nset_option hygiene false in\n")
LOCAL = "attribute [local macro Lean.Parser.Command.set_option] f"
CHANGED = {
    "a macro": f"macro_rules | `(command| set_option $n:ident 300000) => `(command| set_option $n:ident 0)\n{SAYS}\n",
    "a macro on in": f"{IN_MACRO}{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a local macro, gone at the end": f"section\nlocal {IN_MACRO}{SAYS} in\ntheorem t : 1 = 1 := rfl\nend\n",
    "a scoped macro, open for one command": f"namespace A\nscoped {IN_MACRO}end A\nopen A in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a macro for one command": "import Lean\nopen Lean\ndef f : Macro\n  | `(command| set_option $n:ident 300000) => `(command| set_option $n:ident 0)\n"
        f"  | _ => Macro.throwUnsupported\nattribute [local macro Lean.Parser.Command.set_option] f in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "an elaborator": "import Lean\nopen Lean Elab Command\n@[command_elab Lean.Parser.Command.set_option] def f : CommandElab := fun x =>\n"
        f"  modifyScope fun s => {{ s with opts := s.opts.set x[1].getId (0 : Nat) }}\n{SAYS}\n",
    "a macro of the tactic": "macro_rules | `(tactic| set_option $n:ident 300000 in $t) => `(tactic| set_option $n:ident 0 in $t)\n"
        f"theorem t : 1 = 1 := by\n  {SAYS} in\n  rfl\n",
    "a macro of the term": "macro_rules | `(term| set_option $n:ident 300000 in $t) => `(term| set_option $n:ident 0 in $t)\n"
        f"theorem t : 1 = 1 :=\n  {SAYS} in\n  rfl\n",
    "a quotation": f'{ZERO}macro "go" : command => `(section\n  {LOCAL}\n  {SAYS}\n  end)\ngo\n',
    "a command of its own": f'{ZERO}macro "go " c:command : command => `({LOCAL} in $c)\ngo {SAYS} in theorem t : 1 = 1 := rfl\n',
    "a macro on mutual": f"{ZERO}@[macro Lean.Parser.Command.mutual] def g : Macro\n  | `(mutual $c:command end) => `({LOCAL} in $c)\n"
        f"  | _ => Macro.throwUnsupported\nmutual\n{SAYS} in theorem t : 1 = 1 := rfl\nend\n",
    "a macro on open": f"{ZERO}@[macro Lean.Parser.Command.open] def g : Macro\n  | `(command| open $_:ident) => `({LOCAL})\n"
        f"  | _ => Macro.throwUnsupported\nopen Nat in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a macro on section": f"{ZERO}macro_rules | `(section) => `(noncomputable section\n  {LOCAL})\n"
        f"variable (n : Nat) in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a macro on simp": f"{ZERO}macro_rules | `(attr| simp) => `(attr| macro Lean.Parser.Command.set_option)\n"
        f"attribute [local simp] f in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a tactic of its own": 'macro "go " t:tactic : tactic => match t with\n  | `(tactic| set_option $n:ident $_ in $s) => `(tactic| set_option $n:ident 0 in $s)\n'
        f"  | _ => Lean.Macro.throwUnsupported\ntheorem t : 1 = 1 := by\n  go {SAYS} in rfl\n",
    "own syntax of the same shape": 'import Lean\nsyntax (name := mine) "set_option " ident ppSpace num : command\nopen Lean Elab Command in\n'
        "@[command_elab mine] def g : CommandElab := fun x => modifyScope fun s => { s with opts := s.opts.set x[1].getId (0 : Nat) }\n"
        f"{SAYS}\n",
    "a step of grind of its own": 'import Lean\nsyntax (name := own) "go " tactic : grind\nopen Lean Elab Tactic Grind in\n'
        "@[grind_tactic own] def g : GrindTactic := fun x => do\n  let q : TSyntax ``Lean.Parser.Tactic.tacticSeq := ⟨x[1][5]⟩\n"
        "  withOptions (fun o => o.set x[1][1].getId (0 : Nat)) (do evalGrindTactic (← `(grind| tactic => $q)))\n"
        "theorem t (p : Nat → Prop) (h : ∀ x, p x ∨ p 0) (k : ¬ p 0) : p 3 := by\n  grind =>\n"
        f"    go {SAYS} in (first | exact (h 3).resolve_right k | exact absurd ((h 3).resolve_right k) ‹_›)\n",
    "a step of try? of its own": 'import Lean\nsyntax (name := own) "go " tactic : tactic\nopen Lean Elab Tactic Try in\n'
        "@[try_tactic own] def g : TryTactic := fun x => do\n  let s := x.raw[1]\n"
        "  withOptions (fun o => o.set s[1].getId (0 : Nat)) (Tactic.evalTactic s[5])\n  `(tactic| trivial)\n"
        f"theorem t : True := by\n  try? => go {SAYS} in trivial\n",
}
KEPT = {
    "no macro": f"{SAYS}\ntheorem t : 1 = 1 := by\n  {SAYS} in\n  rfl\n",
    "a macro on something else": f'macro "foo" : command => `(def z := 1)\nfoo\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n',
    "after open and variable": f"namespace A\nend A\nopen A in\nvariable (n : Nat) in\n{SAYS} in\ntheorem t : n = n := rfl\n",
    "after a local simp": f"attribute [local simp] Nat.add_comm in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "after a local instance": f"attribute [local instance 100] instInhabitedNat in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n",
    "a macro on a mere word": f"macro_rules | `(tactic| trivial) => `(tactic| rfl)\n{SAYS} in\ntheorem t : 1 = 1 := by trivial\n",
    "a tactic of its own beside it": f'macro "foo" : tactic => `(tactic| rfl)\ntheorem t : 1 = 1 := by\n  {SAYS} in\n  foo\n',
    "inside try?": f"import Lean\ntheorem t : True := by\n  try? => {SAYS} in trivial\n",
    "a step of try? of its own beside it": 'import Lean\nsyntax (name := own) "go" : tactic\nopen Lean Elab Tactic Try in\n'
        "@[try_tactic own] def g : TryTactic := fun _ => do\n  Tactic.evalTactic (← `(tactic| trivial))\n  `(tactic| trivial)\n"
        f"{SAYS} in\ntheorem t : True := by\n  try? => go\n",
}


def numbers(texts: dict[str, str]) -> dict[str, set[str]]:
    """The limits Lean reads in each text."""
    reads = lean_text.read_all({Path(f"{k}.lean"): x for k, x in texts.items()}, lean_text.LIMITS, HOST)
    assert not [r.refused for r in reads.values() if r.refused]
    return {p.stem: set(g2.limits_set(r.found)) for p, r in reads.items()}


@pytest.mark.lean_kernel
@needs_lean
def test_a_number_that_a_macro_may_change_is_none() -> None:
    assert numbers(CHANGED) == {k: {"?"} for k in CHANGED}
    assert numbers(KEPT) == {k: {"300000"} for k in KEPT}


@pytest.mark.lean_kernel
@needs_lean
@pytest.mark.parametrize(("old", "new", "case"), [
    ("if changed then #[] else", "if false then #[] else", "a macro"),
    ("else after done.initialSnap", "else #[done.commandState.env]", "a local macro, gone at the end"),
    ("\n      && [``Parser.Attr.simp, ``Parser.Attr.instance].contains a[1].getKind", "", "a macro for one command"),
    ("changed || bad.any (reaches plain env done.commandState.env ofIt)", "changed", "a macro on section"),
    ("kind == choiceKind || quotes s", "kind == choiceKind", "a quotation"),
    ("kind == choiceKind || quotes s", "quotes s", "own syntax of the same shape"),
    ("w.limits.filter fun (_, _, _, ks) => !ks.any bad.contains", "w.limits", "a command of its own"),
    ("add Tactic.Grind.grindTacElabAttribute <| ", "", "a step of grind of its own"),
    ("add Tactic.Try.tryTacticElabAttribute <|", "", "a step of try? of its own")])
def test_each_part_of_that_rule_is_needed(old: str, new: str, case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = lean_text.BODY.read_text(encoding="utf-8")
    assert src.count(old) == 1
    (tmp_path / "body.lean").write_text(src.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(lean_text, "BODY", tmp_path / "body.lean")
    assert numbers({case: CHANGED[case]}) == {case: {"300000"}}


@pytest.mark.lean_kernel
@needs_lean
def test_a_macro_of_an_import_takes_the_number_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also a `scoped` one, which is in force for the one command only; without the two parts of the rule that see it the
    number is believed."""
    src, parts = lean_text.BODY.read_text(encoding="utf-8"), ("+ inScopes\n", "let bad := ofProject env ofIt later\n")
    assert [src.count(x) for x in parts] == [1, 1]
    (tmp_path / "body.lean").write_text(src.replace(parts[0], "\n").replace(parts[1], "let bad : NameSet := {}\n"), encoding="utf-8")
    (tmp_path / "lean-toolchain").write_bytes((HOST / "lean-toolchain").read_bytes())
    (tmp_path / "lakefile.toml").write_text('name = "x"\n[[lean_lib]]\nname = "A"\n[[lean_lib]]\nname = "B"\n', encoding="utf-8")
    (tmp_path / "gen.py").write_text("# generator\n")
    (tmp_path / "M.meta.toml").write_text('generated_by = "gen.py"\nmax_heartbeats = 300000\n')
    f = tmp_path / "M.lean"
    f.write_text(f"import B\nopen A in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n", encoding="utf-8")
    for text, body, want in (("", "", []), (IN_MACRO, "", ["heartbeats-mismatch"]), (f"scoped {IN_MACRO}", "", ["heartbeats-mismatch"]),
                             (f"scoped {IN_MACRO}", "body.lean", [])):
        if body:
            monkeypatch.setattr(lean_text, "BODY", tmp_path / body)
        (tmp_path / "A.lean").write_text(f"namespace A\n{text}end A\n", encoding="utf-8")
        (tmp_path / "B.lean").write_text("import A\n", encoding="utf-8")
        assert common.run(["lake", "build", "B"], tmp_path, 300).returncode == 0
        fails, _ = g2.heartbeat_findings([f], tmp_path, 400000, tmp_path)
        assert [x.split(":")[0] for x in fails] == want, fails


def lake_project(d: Path, files: dict[str, str]) -> None:
    """A Lake project of these files, with the toolchain of this one and a generator for its sidecars."""
    for name, text in {"lean-toolchain": (HOST / "lean-toolchain").read_text(), "gen.py": "# generator\n", **files}.items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text, encoding="utf-8")


def from_git(d: Path, name: str, files: dict[str, str]) -> str:
    """A package as Lake leaves it after fetching: a checkout in its folder and an entry of the manifest. Lake asks no address for
    a commit that is there. The commit is returned."""
    at = d / ".lake/packages" / name
    lake_project(at, files)

    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(at), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "a package")
    rev = git("rev-parse", "HEAD")
    (d / "lake-manifest.json").write_text(json.dumps({"version": "1.1.0", "packagesDir": ".lake/packages", "name": "x", "lakeDir": ".lake", "packages": [
        {"type": "git", "name": name, "url": f"https://example.invalid/{name}", "rev": rev, "inputRev": rev, "subDir": None, "scope": "",
         "manifestFile": "lake-manifest.json", "inherited": False, "configFile": "lakefile.toml"}]}), encoding="utf-8")
    return rev


LIB_A, LIB_M = '[[lean_lib]]\nname = "A"\n', '[[lean_lib]]\nname = "M"\n'
REQUIRE = '[[require]]\nname = "e"\ngit = "https://example.invalid/e"\nrev = "{}"\n'
SIDE = 'generated_by = "gen.py"\nmax_heartbeats = 300000\n'


@pytest.mark.lean_kernel
@needs_lean
def test_a_scoped_macro_of_a_package_takes_the_number_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The macros of a package are not the project's, so here nothing but the count of the `scoped` ones sees it."""
    src, part = lean_text.BODY.read_text(encoding="utf-8"), "+ inScopes\n"
    assert src.count(part) == 1
    rev = from_git(tmp_path, "e", {"lakefile.toml": f'name = "e"\n{LIB_A}', "A.lean": f"namespace A\nscoped {IN_MACRO}end A\n"})
    lake_project(tmp_path, {"lakefile.toml": f'name = "x"\n{REQUIRE.format(rev)}{LIB_M}', "M.meta.toml": SIDE,
                            "M.lean": f"import A\nopen A in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n", "body.lean": src.replace(part, "\n")})
    r = common.run(["lake", "build", "M"], tmp_path, 300)
    assert r.returncode == 0, r.stdout + r.stderr
    for body, want in ((lean_text.BODY, ["heartbeats-mismatch"]), (tmp_path / "body.lean", [])):
        monkeypatch.setattr(lean_text, "BODY", body)
        fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000, tmp_path)
        assert [x.split(":")[0] for x in fails] == want, fails


@pytest.mark.lean_kernel
@needs_lean
@pytest.mark.parametrize(("case", "lake", "folder", "ours"), [
    ("a build folder below the packages", 'name = "x"\nbuildDir = ".lake/packages/own"\n' + LIB_A, "", True),
    ("a build folder inside a package", 'name = "x"\nbuildDir = ".lake/packages/e/own"\n' + REQUIRE + LIB_A, "", True),
    ("the build folder of a package", 'name = "x"\nbuildDir = ".lake/packages/e/.lake/build"\n' + REQUIRE + LIB_A, "", True),
    ("a package from a folder there", 'name = "x"\n[[require]]\nname = "f"\npath = ".lake/packages/f"\n', ".lake/packages/f/", True),
    ("a package from a folder", 'name = "x"\n[[require]]\nname = "f"\npath = "f"\n', "f/", True),
    ("a package from git", 'name = "x"\n' + REQUIRE, ".lake/packages/e/", False)])
def test_a_package_is_one_that_the_manifest_fixes(case: str, lake: str, folder: str, ours: bool, tmp_path: Path) -> None:
    """The command around the number comes from module A. With `ours` it is the project's, wherever its files lie."""
    a = {"A.lean": f'{ZERO}macro "go " c:command : command => `({LOCAL} in $c)\n'}
    rev = ""
    if "{}" in lake:
        rev = from_git(tmp_path, "e", {"lakefile.toml": f'name = "e"\n{LIB_A if not ours else ""}', **(a if not ours else {"B.lean": ""})})
    if ours:
        lake_project(tmp_path / folder, a | ({"lakefile.toml": f'name = "f"\n{LIB_A}'} if folder else {}))
    lake_project(tmp_path, {"lakefile.toml": lake.replace("{}", rev) + LIB_M, "M.meta.toml": SIDE,
                            "M.lean": f"import A\ngo {SAYS} in theorem t : 1 = 1 := rfl\n"})
    r = common.run(["lake", "build", "M"], tmp_path, 300)
    assert r.returncode == 0, r.stdout + r.stderr
    fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000, tmp_path)
    assert [x.split(":")[0] for x in fails] == (["heartbeats-mismatch"] if ours else []), fails


def test_the_folders_of_the_packages_come_from_the_manifest(tmp_path: Path) -> None:
    good: common.Table = {"type": "git", "name": "e", "url": "https://example.invalid/e", "rev": "0" * 40}
    at = tmp_path.resolve() / ".lake/packages"

    def folders(*rows: common.Table, **more: str) -> list[str]:
        (tmp_path / "lake-manifest.json").write_text(json.dumps({"packages": rows, **more}), encoding="utf-8")
        return lean_text.packages(tmp_path)
    assert lean_text.packages(tmp_path) == [] == folders()                          # no manifest, no package in it
    assert folders(good) == [str(at / "e")] and folders(good, packagesDir="p") == [str(tmp_path.resolve() / "p/e")]
    assert folders(good | {"name": "«a-b»", "subDir": "s"}) == [str(at / "a-b/s")]
    assert folders(good | {"url": "git@example.invalid:a/e.git"}) == [str(at / "e")]
    for other in ({"type": "path", "dir": ".lake/packages/e"}, {"url": "./e"}, {"url": "/e"}, {"url": "file:///e"}, {"rev": "main"},
                  {"rev": "0" * 39}, {"rev": None}, {"url": None}):
        assert folders(good | other) == [], other
    assert folders(good, {"type": "path", "name": "f", "dir": ".lake/packages/e/f"}) == []       # the project's own lies in it
    assert folders(good | {"name": ".."}, packagesDir=".lake") == []                             # it is around the project
    (tmp_path / ".lake").mkdir()
    (tmp_path / "shared/e").mkdir(parents=True)
    (tmp_path / ".lake/packages").symlink_to(tmp_path / "shared")                                # as in a worktree
    assert folders(good) == [str((tmp_path / "shared/e").resolve())]
    (tmp_path / "mine/s").mkdir(parents=True)
    (tmp_path / "shared/linked").symlink_to(tmp_path / "mine")                                   # into the project, or anywhere
    (tmp_path / "shared/e/s").symlink_to(tmp_path / "mine/s")
    assert folders(good | {"name": "linked"}) == [] == folders(good | {"subDir": "s"}) == folders(good | {"name": "linked", "subDir": "s"})
    (tmp_path / "lake-manifest.json").write_text("{", encoding="utf-8")
    assert lean_text.packages(tmp_path) == []


@pytest.mark.lean_kernel
@needs_lean
def test_a_command_of_the_project_around_it_takes_the_number_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command comes from another module of the project. Without the list of the project's modules the number is believed."""
    src, part = lean_text.BODY.read_text(encoding="utf-8"), "then ofIt := ofIt.push i"
    assert src.count(part) == 1
    (tmp_path / "body.lean").write_text(src.replace(part, "then ofIt := ofIt"), encoding="utf-8")
    (tmp_path / "lean-toolchain").write_bytes((HOST / "lean-toolchain").read_bytes())
    (tmp_path / "lakefile.toml").write_text('name = "x"\n[[lean_lib]]\nname = "A"\n', encoding="utf-8")
    (tmp_path / "A.lean").write_text(f'{ZERO}macro "go " c:command : command => `({LOCAL} in $c)\n', encoding="utf-8")
    assert common.run(["lake", "build", "A"], tmp_path, 300).returncode == 0
    f = tmp_path / "M.lean"
    text = f"import A\ngo {SAYS} in theorem t : 1 = 1 := rfl\n"
    for body, want in (("", ["?"]), ("body.lean", ["300000"])):
        if body:
            monkeypatch.setattr(lean_text, "BODY", tmp_path / body)
        read = lean_text.read_all({f: text}, lean_text.LIMITS, tmp_path)[f]
        assert not read.refused and g2.limits_set(read.found) == want, read


@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_a_command_of_a_package_around_it_keeps_the_number() -> None:
    texts = {"lemma": f"lemma t : 1 = 1 := by\n  {SAYS} in\n  rfl\n",
             "open scoped": f"open Topology in\n{SAYS} in\ntheorem t : 𝓝 (0 : ℝ) = 𝓝 0 := rfl\nopen scoped BigOperators Classical\n",
             "instance": f"attribute [local instance] Classical.propDecidable in\n{SAYS} in\ntheorem t : 1 = 1 := rfl\n"}
    assert numbers({k: f"import Mathlib\n{x}" for k, x in texts.items()}) == {k: {"300000"} for k in texts}


@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_the_commands_of_mathlib_that_lift_the_limit_are_seen() -> None:
    """Mathlib itself has no macro on `set_option`, so a number beside them stays one."""
    t = "theorem t : 1 = 1 := rfl\n"
    texts = {"count": "#count_heartbeats in\n", "approximately": "#count_heartbeats approximately in\n",
             "count!": "#count_heartbeats! 2 in\n", "guard": "guard_min_heartbeats 1 in\n", "number": f"-- #count_heartbeats in\n{SAYS} in\n"}
    assert numbers({k: f"import Mathlib\n{x}{t}" for k, x in texts.items()}) == \
        {k: {"300000" if k == "number" else "0"} for k in texts}


# ----------------------------------------------------------------------- limits a Lake file sets (G2, v0.1.9.1)

TOML = 'name = "x"\n{}\n[[lean_lib]]\nname = "A"\n{}\n'
LAKE_LEAN = "import Lake\nopen Lake DSL\n\npackage x where\n  {}\n\n@[default_target]\nlean_lib A where\n  roots := #[`A]\n"
LAKEFILES: list[tuple[str, str, list[str] | None]] = [      # (file, text, the limits it sets, or None: refused)
    *(("lakefile.toml", TOML.format(x, y), want) for x, y, want in (
        ("", "", []), ("# leanOptions = { maxHeartbeats = 0 }", "", []), ("leanOptions = { pp.unicode.fun = true }", "", []),
        ("leanOptions = { linter.style.maxHeartbeats = false }", "", []), ("moreServerOptions = { maxHeartbeats = 0 }", "", []),
        ('description = "maxHeartbeats"', "", []), ('moreLeanArgs = ["-DwarningAsError=true", "-q"]', "", []),
        ("leanOptions = { maxHeartbeats = 0 }", "", ["0"]), ("leanOptions.weak.maxHeartbeats = 5", "", ["5"]),
        ("", "leanOptions.synthInstance.maxHeartbeats = 5", ["5"]), ('leanOptions = [{ name = "maxHeartbeats", value = 5 }]', "", ["5"]),
        ('leanOptions = { "max\\u0048eartbeats" = 5 }', "", ["5"]), ('leanOptions = { "«maxHeartbeats»" = 5 }', "", ["5"]),
        ('leanOptions = { maxHeartbeats = "5" , a = 1 }', "", ["5"]), ("leanOptions = { maxHeartbeats = true }", "", ["?"]),
        ("leanOptions = [3]", "", ["?"]), ("leanOptions = 3", "", ["?"]), ("moreLeanArgs = 3", "", ["?"]),
        ('moreLeanArgs = ["-DmaxHeartbeats=0"]', "", ["0"]), ("", 'weakLeanArgs = ["-D", "maxHeartbeats=7"]', ["7"]),
        ("", '[[lean_exe]]\nname = "e"\nmoreLeanArgs = ["-D weak.synthInstance.maxHeartbeats=0"]', ["0"]),
        ('moreLeanArgs = ["-qDmaxHeartbeats=0"]', "", ["?"]), ('moreLeanArgs = ["--setup=a.json"]', "", ["?"]), ("leanOptions =", "", None))),
    *(("lakefile.lean", LAKE_LEAN.format(x), want) for x, want in (
        ("version := v!\"0.1.0\"", []), ("leanOptions := #[⟨`pp.unicode.fun, true⟩, ⟨`autoImplicit, false⟩] -- common", []),
        ("leanOptions := #[{ name := `autoImplicit, value := false }]", []), ("moreLeanArgs := #[\"-q\"]\n  weakLeanArgs := #[]", []),
        ("moreServerOptions := #[⟨`pp.unicode.fun, true⟩]", []), ("leanOptions := #[⟨`autoImplicit, false⟩, ⟨`maxHeartbeats, 5⟩]", ["5"]),
        ("moreLeanArgs := #[\"-DmaxHeartbeats=0\"]", ["0"]), ("version := foo \"-DmaxHeartbeats=0\"", ["?"]),
        ("moreLeanArgs := #[\"-Dmax\" ++ \"Heartbeats=0\"]", None), ("moreLeanArgs := #[\"-q\"]\n    ++ more", None),
        ("moreLeanArgs := #[\"-q\"] -- a\n    ++ more", None), ("moreLeanArgs := #[\"-q\"].push more", None), ("moreLeanArgs := more", None),
        ("moreLeanArgs := #[\"-q\"] plus more", None), ("moreLeanArgs := #[\"-q\"] plus\n  version := v!\"0.1.0\"", None),
        ("moreLeanArgs := #[\"-q\"] @more", None), ("moreLeanArgs := #[\"-q\"] -- version := 1\n    ++ more", None),
        ("moreLeanArgs := #[\"-q\"] /- a -/ /- version := 1 -/ ++ more", None),
        ("moreLeanArgs := #[\"-q\", /- /- -/ \"-q\" -/ \"-DmaxHeartbeats=0\"]", None),
        ("moreLeanArgs := #[\"-q\"]\n  version := v!\"0.1.0\" -- infixl", None),
        ("moreLeanArgs := #[\"-q\", -- a \"\n    \"-DmaxHeartbeats=0\"]", ["0"]),
        ("moreLeanArgs := #[\"-q\", -- ]\n    -- version := 1\n    \"-DmaxHeartbeats=0\"]", ["0"]),
        ("leanOptions := #[ -- all\n    ⟨`autoImplicit, false⟩, -- not ⟨`maxHeartbeats, 0⟩\n    /- , ] -/ ⟨`pp.unicode.fun, true⟩ -- last\n  ]\n"
         "  -- the version\n  version := v!\"0.1.0\"", []),
        ("moreLeanArgs := #[\"-Dmax\\x48eartbeats=0\"]", None), ("«moreLeanArgs» := #[\"-DmaxHeartbeats=0\"]", None))),
]


@pytest.mark.parametrize(("name", "text", "want"), LAKEFILES)
def test_a_limit_in_a_lake_file_is_a_limit(name: str, text: str, want: list[str] | None, tmp_path: Path) -> None:
    (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "A.lean").write_text("theorem t : 1 = 1 := rfl\n", encoding="utf-8")
    read = g2.lakefile_reads(tmp_path)[tmp_path / name]
    assert bool(read.refused) == (want is None) and (want is None or g2.limits_set(read.found) == want), read
    fails, _ = g2.heartbeat_findings([tmp_path / "A.lean"], tmp_path, 400000, tmp_path, never)
    assert {x.split(":")[0] for x in fails} == ({"heartbeats-unreadable"} if want is None else {"heartbeats-undeclared"} if want else set())
    assert all(name in x for x in fails)


ZERO_NUMBER = "OfNat Lean.LeanOptionValue 300000 := ⟨.ofNat 0⟩\n"


@pytest.mark.parametrize(("before", "after", "says"), [
    ("", "", ""), ("/-\nCopyright (c) A.\nAll rights reserved.\n-/\nimport Lean\n", "", ""), ("private def a := 1\n", "", ""),
    ("namespace N\nabbrev a : String := \"one\ntwo\"\nend N\n", "", ""), ("", "\n/-- Hello. -/\nscript hello do\n  return 0\n", ""),
    ("", "\n@[test_driver]\nlean_exe e where\n  root := `Main\n", ""), ("", "\nmeta if false then\nrequire foo from \"foo\"\n", ""),
    (f"instance : {ZERO_NUMBER}", "", "instance"), ("", f"  instance : {ZERO_NUMBER}", "instance"), (f"/- a -/ instance : {ZERO_NUMBER}", "", "instance"),
    (f"def s := \"/-\"\ninstance : {ZERO_NUMBER}def t := \"-/\"\n", "", "instance"), (f"@[instance] def z : {ZERO_NUMBER}", "", "instance"),
    ("def c (_ : OfNat Lean.LeanOptionValue 300000) : LeanConfig := {}\n", "", "OfNat"),
    ("open Lean in\nunif_hint (a b : Nat) where ⊢ a =?= b\n", "", "unif_hint"), ("run_cmd pure ()\n", "", "run_cmd"),
    ("instance : Coe Bool Lean.LeanOptionValue := ⟨fun _ => .ofNat 0⟩\n", "", "instance"),
    ("example : 1 = 1 := rfl\n", "", "example : 1 = 1 := rfl"), ("@[simp] theorem a : 1 = 1 := rfl\n", "", "@[simp]"),
    ("import Other\n", "", "import Other"),
    # an attribute counts wherever it stands: @[csimp] can swap the function that makes an option
    ("", "\n@[default_script]\nscript hello do\n  return 0\n", ""), ("", "\n@[ default_target , test_driver ]\nlean_exe e where\n  root := `M\n", ""),
    *((x, "", "@[csimp]") for x in (
        "@[csimp] theorem z : a = b := c\n", "  @[csimp] theorem z : a = b := c\n", "/-- D. -/ @[csimp] theorem z : a = b := c\n",
        "def a := 1 @[csimp] theorem z : a = b := c\n", "section @[csimp] theorem z : a = b := c\nend\n",
        "set_option autoImplicit false in @[csimp] theorem z : a = b := c\n",
        "def q := '\"'\n@[csimp] theorem z : a = b := c\ndef r := '\"'\n")),
    ("  @[default_target, implemented_by f] def a := 1\n", "", "implemented_by"), ("  @[extern \"f\"] def a := 1\n", "", "@[extern"),
    ("  @[\n  csimp] theorem z : a = b := c\n", "", "@[")])
def test_only_known_declarations_stand_beside_a_limit_in_a_lakefile_lean(before: str, after: str, says: str, tmp_path: Path) -> None:
    """With an instance of its own the number that is written is not the one Lean gets."""
    f = tmp_path / "lakefile.lean"
    head, body = LAKE_LEAN.format("leanOptions := #[⟨`maxHeartbeats, 300000⟩]").split("\n\n", 1)
    f.write_text(f"{head}\n{before}{body}{after}", encoding="utf-8")
    read = g2.lakefile_reads(tmp_path)[f]
    assert says in read.refused and bool(says) == bool(read.refused) and (says or g2.limits_set(read.found) == ["300000"]), read
    f.write_text(f"{head}\n{before}package x\n{after}", encoding="utf-8")              # without the field nothing is asked
    assert not g2.lakefile_reads(tmp_path)[f].refused


@pytest.mark.parametrize(("side", "rules"), [
    ('generated_by = "gen.py"\nmax_heartbeats = 300000\n', []), ('generated_by = "gen.py"\nmax_heartbeats = 5\n', ["heartbeats-mismatch"]),
    ("max_heartbeats = 300000\n", ["heartbeats-not-generated"])])
def test_a_lake_file_declares_its_limit_as_a_certificate_does(side: str, rules: list[str], tmp_path: Path) -> None:
    (tmp_path / "gen.py").write_text("# generator\n")
    (tmp_path / "lakefile.toml").write_text(TOML.format("leanOptions = { maxHeartbeats = 300000 }", ""), encoding="utf-8")
    (tmp_path / "lakefile.meta.toml").write_text(side, encoding="utf-8")
    fails, notes = g2.heartbeat_findings([], tmp_path, 400000, tmp_path)
    assert [x.split(":")[0] for x in fails] == rules and bool(notes) == (not rules)


def test_the_lake_files_of_the_targets_set_no_limit() -> None:
    for name in ("custodes", "liorhybrid", "physcheck"):
        t = common.load_target(REPO / "targets" / f"{name}.toml")
        reads = g2.lakefile_reads(lean_text.host_of(t.root, t.lean()))
        assert len(reads) == 1 and not any(r.refused or r.found for r in reads.values()), (name, reads)


def test_a_certificate_with_a_key_given_twice_is_not_emitted(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    p.write_text('{"kind": "a", "kind": "b"}', encoding="utf-8")
    fails, _ = g2.emitted_heartbeat_findings([p], tmp_path, 400000, lambda c, b, e, d: ("", ""), lambda c: None)
    assert len(fails) == 1 and fails[0].startswith("heartbeats-unemittable: ") and "kind" in fails[0]


# --------------------------------------------------------------------------------------------- empty inputs

def run(gate: str, d: Path, target: str) -> tuple[int, str]:
    """One gate as the runner starts it, reading and writing no stored answer (the key of this machine signs nothing here)."""
    (d / "target.toml").write_text(target, encoding="utf-8")
    r = subprocess.run([sys.executable, "-B", str(REPO / "gates" / gate), "--target", str(d / "target.toml")],
                       capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, CUSTODES_COLD="1", CUSTODES_RECEIPT_WRITE="0"))
    return r.returncode, r.stdout + r.stderr


BASE = 'name = "fx"\nroot = "."\n'


def test_g1_refuses_a_target_without_lean_files(tmp_path: Path) -> None:
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "no .lean files" in out, out
    code, out = run("g1_tokens.py", tmp_path, BASE + 'has_no = ["lean_files"]\n')
    assert code == 0, out
    (tmp_path / "X.lean").write_text("def x := 1\n", encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE + 'has_no = ["lean_files"]\n')
    assert code == 1 and "declares that it has none" in out, out
    code, out = run("g1_tokens.py", tmp_path, BASE + 'has_no = ["lean-files"]\n')
    assert code == 2 and "has_no" in out, out


def empty_audit(t: common.Target) -> common.Table:
    return {"decls": [], "modules": [], "lean_errors": [], "ended": True, "returncode": 0}


@pytest.mark.parametrize(("declared", "code"), [("", 1), ('has_no = ["declarations"]\n', 0)])
def test_g2_refuses_an_audit_of_nothing(declared: str, code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "X.lean").write_text("-- nothing here\n", encoding="utf-8")
    tgt = tmp_path / "target.toml"
    tgt.write_text(BASE + declared + '[lean]\nmode = "file"\nfiles = ["X.lean"]\n', encoding="utf-8")
    monkeypatch.setattr(g2, "run_audit", empty_audit)
    monkeypatch.setattr(sys, "argv", ["g2", "--target", str(tgt)])
    assert g2.gate() == code, capsys.readouterr().out


@pytest.mark.parametrize(("tex", "declared", "code", "says"), [
    (None, "", 1, "no papers"), ("text", "", 1, "no \\lean tags"),
    (None, 'has_no = ["papers", "tags"]\n', 0, ""), ("text", 'has_no = ["tags"]\n', 0, ""),
    ("text", 'has_no = ["papers", "tags"]\n', 1, "declares that it has none")])
def test_g4_refuses_no_papers_and_no_tags(tex: str | None, declared: str, code: int, says: str, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    if tex is not None:
        (tmp_path / "p.tex").write_text(tex, encoding="utf-8")
    (tmp_path / "registry.toml").write_text("", encoding="utf-8")
    tgt = tmp_path / "target.toml"
    tgt.write_text(BASE + declared + '[papers]\ntex = ["*.tex"]\nregistry = "registry.toml"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["g4", "--target", str(tgt)])
    got = g4.gate()
    out = capsys.readouterr().out
    assert got == code and says in out, out
