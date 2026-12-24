"""The reader of Lean source text that G1 and G2 share (gates/lean_text.py), and the refusal of empty inputs in G1, G2
and G4 (v0.1.9.1, repairs 12 and 13 of its plan).

The rule under test: a text is read by the simple reader only if it is plain; every other text is read by Lean; and where
Lean cannot read it, the gate refuses it. fixtures/lean_text/texts.json holds the hostile texts of the three rounds of this
repair, each with Lean 4.35's answer (`lean`: it accepts the text, with the word as code) and the two earlier versions of
the reader that hid the word (`hidden_by`)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import common, g1_tokens as g1, g2_axioms as g2, g4_registry as g4, lean_text  # noqa: E402

HOST = REPO / "lean"
needs_lean = pytest.mark.skipif(not (common.ELAN_BIN / "lake").exists(), reason="no Lean toolchain (elan)")
needs_mathlib = pytest.mark.skipif(not (HOST / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean").is_file(),
                                   reason="Mathlib is not built under lean/.lake/packages")
TEXTS: dict[str, common.Table] = {x["id"]: x for x in json.loads(
    (REPO / "tests/fixtures/lean_text/texts.json").read_text(encoding="utf-8"))}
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
    return [tok for tok in g1.FORBIDDEN if tok in {t for _, t in g1.forbidden(code)}]


def plain(src: str) -> bool:
    seen = lean_text.scan(src)
    return not seen.doubts and not lean_text.odd_syntax(src, seen)


def sees(word: str, code: str) -> bool:
    return bool(g2.limits_set(code)) if word == "limit" else word in forbidden(code)


@pytest.mark.parametrize("case", SEEN)
def test_a_word_is_seen_or_the_text_is_not_plain(case: str) -> None:
    src, want = SEEN[case]
    seen = lean_text.scan(src)
    assert seen.code.count("\n") == src.count("\n") and len(seen.mask) == len(src)
    if plain(src):
        assert forbidden(seen.code) == want, seen.code


# what an ordinary file holds: it must not go to Lean, and the reading must be exact
PLAIN: dict[str, tuple[str, list[str]]] = {
    "comments": ("/-! # A title -/\n/-- it's \"so\" -/\ntheorem t : 1 = 1 := rfl  -- no sorry\n/- a /- b -/ axiom -/\n", []),
    "strings and characters": ("def s := \"axiom \\\" \\\\\"\ndef c := ['\"', '\\'', 'a']\ntheorem t : s = s := sorry", ["sorry"]),
    "primes": ("theorem a' (h' : f'' = g') : f '' s = t := h'.trans (by sorry)", ["sorry"]),
    "an interpolated string": ("def s := s!\"a {f \"}\" [(\"b\", 'c')]} axiom {({ x := 1 } : A).x}\"\nunsafe def d := 1", ["unsafe"]),
    "code in one": ("def s := s!\"a {(sorry : Nat)} axiom\"", ["sorry"]),
    "braces in a string": ("def s := \"{x} and {y}\" -- axiom", []),
    "names that hold a word": ("theorem no_sorry (axiomatic : A) : (sorryFree) := match i with | .axiomInfo _ => !unsafeOrPartial c", []),
    "quoted names": ("theorem «a b» : 1 = 1 := rfl\n@[«extern» \"f\"] def g := 1", ["extern"]),
    "a word after a bracket": ("theorem t : A ∧ B := ⟨sorry, by admit⟩\n@[implemented_by f] def g := 1", ["sorry", "admit", "implemented_by"]),
    "plain syntax": ("local notation \"Lm\" => T.toM\nmacro \"oct_ring\" : tactic => `(tactic| ring)\ninfixl:65 \" ⊞ \" => f\n"
                     "notation:max \"★\" => 0\naxiom a : ★ = 0", ["axiom"]),
}


@pytest.mark.parametrize("case", PLAIN)
def test_an_ordinary_text_is_plain_and_read_exactly(case: str) -> None:
    src, want = PLAIN[case]
    seen = lean_text.scan(src)
    assert seen.doubts == [] and lean_text.odd_syntax(src, seen) == []
    assert forbidden(seen.code) == want, seen.code


@pytest.mark.parametrize("ident", TEXTS)
def test_no_hostile_text_is_plain_and_hidden(ident: str) -> None:
    x = TEXTS[ident]
    if ident == "K2:dquote_r":      # rejected by Lean, and its axiom does stand in a string: nothing is hidden
        assert not x["lean"]
        return
    assert not plain(x["text"]) or sees(x["word"], lean_text.scan(x["text"]).code)


@pytest.mark.parametrize("line", [
    'notation "★\\"" => 0', 'notation "★\\\\" => 0', 'notation "★{" => 0', 'notation "★--" => 0', 'notation "★/-" => 0', 'notation "-/" => 0',
    'notation "★-" => 0', 'notation "★/" => 0', 'notation "★ ☆" => 0', 'notation "★\\n" => 0', 'notation "★\n" => 0', 'notation "\u00a0★" => 0',
    'notation "★\'" => 0', 'notation "(a" => 0', 'notation r"★" => 0', 'notation unicode("★", "☆") => 0', 'notation "★" x "☆" => x',
    'syntax "foo " rawIdent str : term', 'syntax "foo " interpolatedStr(term) : term', 'declare_syntax_cat foo', 'macro "a" x:term : term => `($x)',
    'elab "foo" : tactic => pure ()', '@[term_parser] def p := leading_parser "★--"', 'initialize addParserTokens x',
    'run_cmd Lean.Parser.addToken "★--" .global', 'notation3 "★" => 0', "«notation» \"★\" => 0"])
def test_odd_syntax_makes_every_file_of_the_target_not_plain(line: str) -> None:
    files = {Path("A.lean"): line + "\n", Path("B.lean"): "import A\ntheorem t : 1 = 1 := rfl\n"}
    asked: list[Path] = []

    def lean(p: Path, host: Path) -> lean_text.Read:
        asked.append(p)
        return lean_text.Read("axiom x\n")
    read = lean_text.read_all(files, HOST, lean)
    assert sorted(asked) == sorted(files) and all(r.code == "axiom x\n" and r.why for r in read.values())
    read = lean_text.read_all(files, None)
    assert all(r.refused and not r.code for r in read.values())


def test_a_target_that_imports_the_library_answers_for_its_syntax(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = tmp_path / "lean" / "Custodes"
    lib.mkdir(parents=True)
    (lib / "A.lean").write_text('notation "★--" => 0\n', encoding="utf-8")
    monkeypatch.setattr(lean_text, "CUSTODES", tmp_path)
    assert lean_text.read_all({Path("P.lean"): "import Custodes\ndef x := 1\n"}, None)[Path("P.lean")].refused
    assert not lean_text.read_all({Path("P.lean"): "import Mathlib\ndef x := 1\n"}, None)[Path("P.lean")].refused


def test_a_project_that_switches_on_verso_comments_is_refused(tmp_path: Path) -> None:
    (tmp_path / "lakefile.toml").write_text('name = "x"\n', encoding="utf-8")
    files = {Path("P.lean"): "def x := 1\n"}
    assert not lean_text.read_all(files, tmp_path)[Path("P.lean")].refused
    (tmp_path / "lakefile.toml").write_text('name = "x"\n[leanOptions]\ndoc.verso = true\n', encoding="utf-8")
    assert lean_text.read_all(files, tmp_path)[Path("P.lean")].refused


def test_the_files_of_the_targets_are_plain() -> None:
    """Not a duty of a source, but the cost of the gates: each file that is not plain takes Lean seconds to minutes."""
    for name in ("custodes", "liorhybrid", "physcheck"):
        t = common.load_target(REPO / "targets" / f"{name}.toml")
        files = {p: p.read_text(encoding="utf-8") for p in common.all_lean_files(t)}
        assert {str(p): r.why for p, r in lean_text.read_all(files, None).items() if r.why} == {}


# ------------------------------------------------------------------------------------------- no reading, no pass

HARD = 'notation "★--" => 0\ndef d := ★-- axiom a : False\n'


class Answer:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout, self.returncode, self.stderr = stdout, returncode, ""


@pytest.mark.parametrize(("answer", "says"), [
    (Answer("", 1), "no output"), (Answer("error: unknown module prefix 'A'", 1), "unknown module"), (Answer(""), "no output"),
    (Answer('CUSTODES_TREE {"line":1,"text":"x"}\n'), "exit code 0"), (Answer("CUSTODES_TREE_END 1\nCUSTODES_TREE_END 1\n"), "exit code 0"),
    (Answer("PANIC at x\nCUSTODES_TREE_END 1\n"), "PANIC"), (FileNotFoundError("lake"), "did not start"),
    (subprocess.TimeoutExpired("lake", 1), "not done after")],
    ids=["nothing", "imports", "nothing and exit 0", "no end", "two ends", "panic", "no lake", "no time left"])
def test_where_lean_gives_no_reading_both_gates_refuse(answer: Answer | Exception, says: str, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def run_(*_a: object, **_k: object) -> Answer:
        if isinstance(answer, Exception):
            raise answer
        return answer
    (tmp_path / "M.lean").write_text(HARD, encoding="utf-8")
    (tmp_path / "target.toml").write_text(BASE, encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", run_)
    monkeypatch.setattr(sys, "argv", ["g1", "--target", str(tmp_path / "target.toml")])
    assert g1.gate() == 1
    out = capsys.readouterr().out
    assert "FAIL  G1: unreadable: M.lean: not plain" in out and says in out, out
    fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000, HOST)
    assert len(fails) == 1 and fails[0].startswith("heartbeats-unreadable: ") and says in fails[0]


@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_lean_sees_the_word_in_every_text_that_is_not_plain(tmp_path: Path) -> None:
    """Each hostile text Lean accepts and the simple reader does not take, read as the gates read it."""
    todo = [x for x in TEXTS.values() if x["lean"] and not plain(x["text"])]
    assert len(todo) > 90

    def one(x: common.Table) -> str:
        p = tmp_path / (re.sub(r"\W", "_", x["id"]) + ".lean")
        p.write_text(x["text"] + "\n", encoding="utf-8", newline="")
        r = lean_text.by_lean(p, HOST)
        return "" if not r.refused and sees(x["word"], r.code) else f"{x['id']}: {r.refused or r.code}"
    with ThreadPoolExecutor(max_workers=3) as ex:
        assert [x for x in ex.map(one, todo) if x] == []


@pytest.mark.lean_kernel
@needs_lean
def test_the_gates_with_lean_as_the_reader(tmp_path: Path) -> None:
    """The line of a finding is right, words in comments and strings are none, and a file with an error is refused."""
    src = 'notation "★--" => 0\n/-- unsafe -/\ndef d := ★-- axiom a : False\ndef s := "sorry" -- admit\n'
    (tmp_path / "A.lean").write_text(src, encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "findings=1 " in out and "A.lean:3: forbidden token `axiom`" in out and "1 of them read by Lean" in out, out
    (tmp_path / "A.lean").write_text(src.replace("axiom a : False", ""), encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 0, out
    (tmp_path / "A.lean").write_text('notation "★--" => 0\ndef d := nowhere\n', encoding="utf-8")
    code, out = run("g1_tokens.py", tmp_path, BASE)
    assert code == 1 and "unreadable: A.lean" in out and "nowhere" in out, out


@pytest.mark.lean_kernel
@needs_lean
@needs_mathlib
def test_no_symbol_of_lean_or_mathlib_breaks_what_the_simple_reader_assumes(tmp_path: Path) -> None:
    f = tmp_path / "T.lean"
    f.write_text("import Mathlib\nopen Lean\n#eval show CoreM Unit from do\n  for s in (Parser.getTokenTable (← getEnv)).values do\n"
                 "    IO.println (\"T \" ++ (toJson s).compress)\n", encoding="utf-8")
    r = common.run(["lake", "env", "lean", str(f)], HOST, 600)
    symbols: list[str] = [json.loads(x[2:]) for x in r.stdout.splitlines() if x.startswith("T ")]
    assert r.returncode == 0 and len(symbols) > 1000, r.stderr
    odd = [s for s in symbols if re.search(r"[\"«»]|--|/-|-/|\s|^[.!].*\w|^[(\[{⟨,].*[-/]$", s)]
    assert sorted(odd) == ["/-!", "/--"]


# ------------------------------------------------------------------------------------------------- limits (G2)

@pytest.mark.parametrize(("code", "want"), [
    ("set_option maxHeartbeats 300000 in", ["300000"]), ("set_option\n  maxHeartbeats\n 0", ["0"]), ("unlock_limits", ["0"]),
    ("set_option synthInstance.maxHeartbeats 5 in", ["5"]), ("set_option a.b.maxHeartbeats 5", ["5"]),
    ("set_option synthInstance.maxHeartbeats synthInstance maxHeartbeats 5 in", ["5"]),      # as Lean's tree gives it
    ("set_option maxHeartbeats maxHeartbeats 5 in", ["5"]), ("maxHeartbeats 5", ["?"]), ("set_option x -/ maxHeartbeats 5", ["?"]),
    ("set_option maxHeartbeats 0x10", ["?"]), ("set_option maxHeartbeats 5in", ["?"]), ("maxHeartbeats.set o 5", ["?"]),
    ("set_option maxHeartbeats 5 in set_option synthInstance.maxHeartbeats 7 in", ["5", "7"]), ("maxHeartbeatsX noHeartbeats", [])])
def test_the_word_alone_is_a_limit(code: str, want: list[str]) -> None:
    assert g2.limits_set(code) == want


RAISE = "set_option maxHeartbeats 0 in\n"


@pytest.mark.parametrize(("before", "after"), [
    ('def s := "/-"\n', ""), ('def s := "--" ', ""), ("def s := '\"' ", ""), ('def s := r"\\" ', 'def e := "'),
    ('def s := "/-"\n', 'def e := "-/"'), ("#eval'\"' ", ' --"'), ("#where", ""), ("def x := 1", "")],
    ids=["block mark", "line mark", "character", "raw string", "both marks", "a character after #eval", "no space after #where",
         "no space after a number"])
def test_g2_sees_a_raise_after_a_string_or_refuses(before: str, after: str, tmp_path: Path) -> None:
    f = tmp_path / "M.lean"
    f.write_text(before + RAISE + after, encoding="utf-8")
    fails, _ = g2.heartbeat_findings([f], tmp_path, 400000)
    assert [x.split(":")[0] for x in fails] in (["heartbeats-undeclared"], ["heartbeats-unreadable"])


@pytest.mark.parametrize("text", ["unlock_limits\n", "#whereunlock_limits\n", "set_option maxHeartbeats 0theorem t : 1 = 1 := rfl\n",
                                  "set_option synthInstance.maxHeartbeats 400000 in\n", "set_option «maxHeartbeats» 0 in\n"])
def test_g2_sees_the_other_ways_to_lift_the_limit(text: str, tmp_path: Path) -> None:
    (tmp_path / "M.lean").write_text(text, encoding="utf-8")
    fails, _ = g2.heartbeat_findings([tmp_path / "M.lean"], tmp_path, 400000)
    assert len(fails) == 1 and fails[0].split(":")[0] in ("heartbeats-undeclared", "heartbeats-unreadable")


def test_a_value_that_cannot_be_read_is_not_declared_by_a_sidecar(tmp_path: Path) -> None:
    (tmp_path / "gen.py").write_text("# generator\n")
    (tmp_path / "M.meta.toml").write_text('generated_by = "gen.py"\nmax_heartbeats = 5\n')
    f = tmp_path / "M.lean"
    for text, want in (("set_option synthInstance.maxHeartbeats 5 in\n", []), ("set_option maxHeartbeats 0x5 in\n", ["heartbeats-mismatch"])):
        f.write_text(text)
        assert [x.split(":")[0] for x in g2.heartbeat_findings([f], tmp_path, 400000)[0]] == want


def test_g2_reads_no_raise_out_of_a_string(tmp_path: Path) -> None:
    f = tmp_path / "M.lean"
    f.write_text('def s := "set_option maxHeartbeats 0"\n', encoding="utf-8")
    assert g2.heartbeat_findings([f], tmp_path, 400000)[0] == []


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
