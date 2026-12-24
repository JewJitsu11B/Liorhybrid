"""The reader of Lean source text that G1 and G2 share (gates/lean_text.py), and the refusal of empty inputs in G1, G2
and G4 (v0.1.9.1, repairs 12 and 13 of its plan)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import common, g1_tokens as g1, g2_axioms as g2, g4_registry as g4, lean_text  # noqa: E402

Q = '"'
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


def forbidden(code: str) -> list[str]:
    return [tok for tok, rx in g1.FORBIDDEN.items() if re.search(rx, code)]


@pytest.mark.parametrize("case", SEEN)
def test_g1_sees_code_and_only_code(case: str) -> None:
    src, want = SEEN[case]
    code = g1.strip_comments_and_strings(src)
    assert forbidden(code) == want, code
    assert code.count("\n") == src.count("\n")


def test_every_word_of_g1_is_set_apart() -> None:
    assert set(g1.FORBIDDEN) <= set(lean_text.WATCHED)
    for word in lean_text.WATCHED:
        assert re.search(rf"\b{word}\b", lean_text.code_only(f"def x := 1{word}² 2")), word


def test_a_text_with_too_many_readings_is_shown_whole() -> None:
    src = 'f "{" ' * 400 + "-- axiom"
    assert forbidden(lean_text.code_only(src)) == ["axiom"]


def test_g1_reads_a_symbol_that_another_file_declares(tmp_path: Path) -> None:
    (tmp_path / "A.lean").write_text('notation "★--" => 0\n', encoding="utf-8")
    (tmp_path / "B.lean").write_text("import A\ndef d := ★-- axiom a : False\n", encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "B.lean:2: forbidden token `axiom`" in out, out


RAISE = "set_option maxHeartbeats 0 in\n"


@pytest.mark.parametrize(("before", "after"), [
    ('def s := "/-"\n', ""), ('def s := "--" ', ""), ("def s := '\"' ", ""), ('def s := r"\\" ', 'def e := "'),
    ('def s := "/-"\n', 'def e := "-/"'), ("#eval'\"' ", ' --"'), ("#where", ""), ("def x := 1", "")],
    ids=["block mark", "line mark", "character", "raw string", "both marks", "a character after #eval", "no space after #where",
         "no space after a number"])
def test_g2_sees_a_raise_after_a_string(before: str, after: str, tmp_path: Path) -> None:
    f = tmp_path / "M.lean"
    f.write_text(before + RAISE + after, encoding="utf-8")
    fails, _ = g2.heartbeat_findings([f], tmp_path, 400000)
    assert [x.split(":")[0] for x in fails] == ["heartbeats-undeclared"]


@pytest.mark.parametrize("text", ["unlock_limits\n", "#whereunlock_limits\n", "set_option maxHeartbeats 0theorem t : 1 = 1 := rfl\n"])
def test_g2_sees_the_other_ways_to_lift_the_limit(text: str, tmp_path: Path) -> None:
    (tmp_path / "M.lean").write_text(text, encoding="utf-8")
    fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000)
    assert len(fails) == 1 and "maxHeartbeats 0 is not declared" in fails[0]


def test_g2_reads_no_raise_out_of_a_string_and_sees_a_quoted_option(tmp_path: Path) -> None:
    f = tmp_path / "M.lean"
    f.write_text('def s := "set_option maxHeartbeats 0"\n', encoding="utf-8")
    assert g2.heartbeat_findings([f], tmp_path, 400000)[0] == []
    f.write_text("set_option «maxHeartbeats» 0 in\n", encoding="utf-8")
    assert len(g2.heartbeat_findings([f], tmp_path, 400000)[0]) == 1


# --------------------------------------------------------------------------------------------- empty inputs

def run(gate: str, d: Path, target: str) -> tuple[int, str]:
    (d / "target.toml").write_text(target, encoding="utf-8")
    r = subprocess.run([sys.executable, "-B", str(REPO / "gates" / gate), "--target", str(d / "target.toml")],
                       capture_output=True, text=True, timeout=300)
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
