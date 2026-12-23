"""The scope rule `structure-not-meaning` (v0.1.9 step 13a; custodes_cert.scope_rules, run by gates/famscope_check.py): a theorem of
Semiotics.Readings, Semiotics.Histories or Games.Signaling is about stated relabelings or a stated game, and a paragraph that cites
one and speaks of what a sign means has to show the denial in its fixed wording.

The four sentences of the planted cases are fixed, and so are the list of phrases and the wording of the denial. The rule is there
for slips made in good faith; its text names what it does not see, and `LIMITS` below shows that this is so. The reader of LaTeX and
Markdown is that of `image-not-dynamics`, with its own long tables in tests/test_image_rule_table.py.

Every check that can be weakened has a sabotage: a copy named *_sabotage_tmp in tmp_path, which must then decide a row wrongly."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import scope_rules as sr  # noqa: E402
from gates.common import toml_loads  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
RULES = ROOT / "python" / "custodes_cert" / "scope_rules.py"
GATE = ROOT / "gates" / "famscope_check.py"
FS = ROOT / "gates" / "fixtures" / "famscope"
RULE = "structure-not-meaning"
DENIAL = "The theorem does not say what the slogan means."

# the planted cases: folder of the fixture -> its sentence
CASES = {
    "fail_slogan_cited_for_meaning": "By `perm_slogan` the slogan means something different to each community.",
    "fail_message_cited_for_meaning": "By `conflict_no_separating` the advertisement means nothing to its readers.",
    "pass_slogan_meaning_denied": "By `perm_slogan` the three stated relabelings admit no common reading; the theorem does not say "
                                  "what the slogan means.",
    "pass_message_meaning_denied": "By `conflict_no_separating` the stated game has no pure equilibrium in which the message tells "
                                   "the state; the theorem does not say what a message means.",
}


def refused(text: str, tex: bool = False, rules: ModuleType = sr) -> bool:
    found: list[str] = rules.structure_meaning_violations(text, tex=tex)
    assert all(v.startswith(f"{RULE}: paragraph ") for v in found), found
    return bool(found)


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def famscope(script: Path, case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--case", str(case / "case.toml")], capture_output=True, text=True, timeout=120)


# ------------------------------------------------------------------------------------------- the four sentences

@pytest.mark.parametrize("case", CASES)
def test_the_planted_sentences_are_decided_as_written(case: str) -> None:
    text = (FS / case / "paper.md").read_text(encoding="utf-8")
    assert text == CASES[case] + "\n"
    assert refused(text) == refused(text.replace("_", r"\_"), tex=True) == case.startswith("fail_")


@pytest.mark.parametrize("name", ["paper.md", "paper.tex"])
@pytest.mark.parametrize("case", CASES)
def test_the_gate_decides_them_alike_in_both_kinds_of_document(case: str, name: str, tmp_path: Path) -> None:
    (tmp_path / "case.toml").write_text(f'[famscope]\ntexts = ["{name}"]\n', encoding="utf-8")
    (tmp_path / name).write_text(CASES[case].replace("_", r"\_") if name.endswith(".tex") else CASES[case], encoding="utf-8")
    r = famscope(GATE, tmp_path)
    bad = case.startswith("fail_")
    assert r.returncode == bad and (f"{RULE}: {name}: paragraph 1 (line 1) cites" in r.stdout) == bad, r.stdout
    assert (f"{RULE}: 1 documents checked, none cites a theorem about a structure for what a sign means" in r.stdout) != bad, r.stdout


def test_the_gate_without_the_rule_is_caught(tmp_path: Path) -> None:
    src = GATE.read_text(encoding="utf-8")
    old = "getattr(scope_rules, function)(text, tex=p.suffix == \".tex\")"
    assert src.count(old) == 1
    sab = tmp_path / f"famscope_check_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, f'[] if rule == "{RULE}" else {old}'), GATE), encoding="utf-8")
        left = [case for case in CASES if famscope(sab, FS / case).returncode == 0]
    finally:
        sab.unlink(missing_ok=True)
    assert left == list(CASES), "the planted cases do not notice a gate without the rule"


# ------------------------------------------------------------------------------------------- the names

def differing(decl: dict[str, Any], names: dict[str, tuple[str, ...]]) -> set[str]:
    """The names, with their family, that stand on one side only."""
    declared = {(f["id"], x) for f in decl["library_family"] if f.get("scope_rule") == RULE for x in f["theorems"]}
    return {f"{fam}/{x}" for fam, x in declared ^ {(fam, x) for fam, xs in names.items() for x in xs}}


def test_the_rule_reads_exactly_the_declared_theorems() -> None:
    """One name missing on either side is a difference, whichever name and side."""
    decl: dict[str, Any] = toml_loads((ROOT / "gates" / "g8_family_scope.toml").read_text(encoding="utf-8"))
    assert differing(decl, sr.STRUCTURE_THEOREMS) == set()
    count = 0
    for fam, names in sr.STRUCTURE_THEOREMS.items():
        entry = next(f for f in decl["library_family"] if f["id"] == fam)
        for x in names:
            less = {**sr.STRUCTURE_THEOREMS, fam: tuple(y for y in names if y != x)}
            assert differing(decl, less) == {f"{fam}/{x}"}
            fewer = {"library_family": [{**entry, "theorems": [y for y in names if y != x]},
                                        *(f for f in decl["library_family"] if f is not entry)]}
            assert differing(fewer, sr.STRUCTURE_THEOREMS) == {f"{fam}/{x}"}
            count += 1
    assert count == 6 + 5 + 8


NAMES = [x for xs in sr.STRUCTURE_THEOREMS.values() for x in xs]
MODULES = ["Semiotics.Readings", "Custodes.Semiotics.Histories", "lean/Custodes/Games/Signaling.lean", "Games.Signaling",
           "Semiotics/Readings", "Readings.lean", "Histories.lean", "Signaling.lean"]


@pytest.mark.parametrize("name", NAMES + MODULES)
def test_every_declared_name_and_the_modules_are_read(name: str) -> None:
    tex = name.replace("_", r"\_")
    assert refused(f"By {name} the sign has a meaning.") and refused(f"By `{name}` the sign has a meaning.")
    assert refused(rf"By \texttt{{{tex}}} the sign has a meaning.", tex=True) and refused(rf"By \lean{{{tex}}} the sign has a meaning.", tex=True)


@pytest.mark.parametrize("name", [f"{x}{y}{z}" for x in ("perm_slogan", "hol_loop", "alike_iff") for y, z in (("_two", ""), ("s", ""), ("2", ""))]
                         + ["superperm_slogan", "my_hol_loop", "Readings", "Histories", "Signaling", "the readings", "PreSemiotics.ReadingsOfX"])
def test_a_longer_word_or_a_plain_word_is_no_name(name: str) -> None:
    assert not refused(f"By {name} the sign means nothing.")


# ------------------------------------------------------------------------------------------- the phrases and the denial

PHRASES = [
    "the slogan means something else", "it means of course nothing", "the slogans mean the same", "they mean different things",
    "the signs mean nothing", "this is what was meant", "it has a meaning", "the meanings differ", "the sign is meaningful",
    "the sign is meaningless", "it shows what each community understands", "it shows what the slogan is understood to say",
    "it shows what they understand", "it shows what each of the three communities in the table understands",
    "the signs mean what each table lists", "the signs mean something", "the signs mean anything", "the signs mean everything",
    "the signs mean one thing", "the signs mean the opposite",
]
NO_PHRASES = [
    "no reading fits all three", "it is shown by means of a table", "it is by no means the last one", "a common reading exists by any means",
    "the mean of the three offsets is zero", "the means of transport is a table", "the reader understands the table",
    "it shows what each of the three communities in the second table understands", "it shows what understood tables are",
    "the reading is reached by means that the table lists", "the table may by all means be read twice",
]
DENIALS = [
    DENIAL, "They do not say what the signs mean.", "It does not say what a message means.", "This does not say what the sign of the "
    "third community means.", "The theorems do **not** say what a sign means.", "It does not say what `x` means.",
]
NO_DENIALS = [
    "It does not say what the slogan is.", "It does say what the slogan means.", "The slogan does not mean the same to all.",
    "It does not say what the slogan says and means.", "It does not say what is true, or what it means.",
    "It does not say what the community, which is large, means.", "It does not say whether the slogan means it.",
    "It does not say what means.", "It does not say what one two three four five six seven means.",
]


@pytest.mark.parametrize("text", PHRASES)
def test_a_phrase_about_meaning_is_refused(text: str) -> None:
    assert refused(f"By perm_slogan {text}.") and refused(f"By perm_slogan {text}.".replace("_", r"\_"), tex=True)
    assert not refused(f"By another theorem {text}.") and not refused(f"By perm_slogan {text}. {DENIAL}")


@pytest.mark.parametrize("text", NO_PHRASES)
def test_other_sentences_are_not_refused(text: str) -> None:
    assert not refused(f"By perm_slogan {text}.")


@pytest.mark.parametrize("text", DENIALS)
def test_the_denial_in_singular_and_plural(text: str) -> None:
    assert not refused(f"By perm_slogan the sign has no common meaning. {text}")


# None of these words may stand between "what" and "means" in the denial: the words of the rule, spelled out here.
ENDS_THE_DENIAL = ("and", "or", "but", "nor", "so", "yet", "that", "which", "who", "because", "since", "as", "if", "when", "while",
                   "though", "although", "is", "are", "was", "were", "be", "does", "do", "did", "has", "have", "had", "mean", "means")


@pytest.mark.parametrize("word", ENDS_THE_DENIAL)
def test_a_word_that_ends_the_denial(word: str) -> None:
    text = "By perm_slogan the sign has no common meaning. It does not say what {} it means."
    assert refused(text.format(word)) and not refused(text.format(f"{word}x"))


@pytest.mark.parametrize("text", NO_DENIALS)
def test_another_wording_is_no_denial(text: str) -> None:
    assert refused(f"By perm_slogan the sign has no common meaning. {text}")


CLAIM = "By perm_slogan the slogan means nothing."


@pytest.mark.parametrize("text,tex", [
    (f"{CLAIM}\n\n{DENIAL}", False), (f"{DENIAL}\n\n{CLAIM}", False), (f"- {CLAIM}\n\n- {DENIAL}", False),
    (f"{CLAIM} <!-- {DENIAL} -->", False), (f"[//]: # ({DENIAL})\n\n{CLAIM}", False),
    (rf"By perm\_slogan the slogan means nothing. % {DENIAL}", True),
    (rf"By perm\_slogan the slogan means nothing. \iffalse {DENIAL} \fi", True),
    ("By perm\\_slogan the slogan means nothing.\n\\begin{comment}\n" + DENIAL + "\n\\end{comment}", True),
    (rf"By perm\_slogan the slogan means nothing.\par" + f"\n\n{DENIAL}", True),
])
def test_a_denial_elsewhere_or_out_of_sight_does_not_count(text: str, tex: bool) -> None:
    assert refused(text, tex)


def test_the_message_names_the_place_and_the_way_through() -> None:
    v = sr.structure_meaning_violations(f"# Title\n\nIntro.\n \n{CLAIM}\n\n{CLAIM}\n")
    assert [x.split(" cites")[0] for x in v] == [f"{RULE}: paragraph 3 (line 5)", f"{RULE}: paragraph 4 (line 7)"]
    assert all('passes once a reader sees in it that the theorem "does not say what ... means"' in x for x in v)
    assert sr.structure_meaning_violations("") == []


# What the rule does not see, as its text says. A change of these rows is a change of the rule and of that text.
LIMITS = [
    ("By perm_slogan each community takes the slogan for a promise.", "other words"),
    ("By perm_slogan the slogan signifies something else to each community.", "other words"),
    ("By perm_slogan no reading fits.\n\nSo the slogan means nothing.", "two paragraphs"),
    ("The theorem about the slogan shows that it means nothing.", "no name"),
    (f"{DENIAL} But perm_slogan shows that it means nothing.", "the denial, then the claim"),
]


@pytest.mark.parametrize("text,why", LIMITS)
def test_the_named_limits_are_as_the_text_of_the_rule_says(text: str, why: str) -> None:
    assert not refused(text), why
    doc = " ".join((sr.__doc__ or "").split("`structure-not-meaning`", 1)[1].split())
    for said in ("in words outside the list", "over two paragraphs", "without the name of a theorem or a module",
                 "a denial followed by the claim", "no defense against one who hides a text"):
        assert said in doc, said


def test_an_honest_refusal_costs_one_sentence() -> None:
    text = "By perm_slogan any two overlaps agree; this means that no reading fits all three."
    assert refused(text) and not refused(f"{text} {DENIAL}")
    assert not refused(text.replace("this means that", "so"))


# ------------------------------------------------------------------------------------------- weakened copies of the rule

HIDDEN = f"{CLAIM} <!-- {DENIAL} -->"


def test_without_tex_a_text_is_read_as_markdown() -> None:
    assert sr.structure_meaning_violations(HIDDEN) and not sr.structure_meaning_violations(HIDDEN, tex=True)


# (what is taken away, text replaced, replacement, a paragraph that the copy decides wrongly, whether the rule refuses it)
WEAK: list[tuple[str, str, str, str, bool]] = [
    ("one name", '"scale_iff", "perm_slogan",', '"scale_iff",', CLAIM, True),
    ("the modules", r'r"|Semiotics[./](?:Readings|Histories)|Games[./]Signaling|(?:Readings|Histories|Signaling)\.lean)")', 'r")")',
     "By Semiotics.Readings the slogan means nothing.", True),
    ("the start of a name", r'rf"(?<![A-Za-z0-9_]){_STRUCTURE}(?![A-Za-z0-9_])"', r'rf"{_STRUCTURE}(?![A-Za-z0-9_])"',
     "By superperm_slogan the slogan means nothing.", False),
    ("the end of a name", r'rf"(?<![A-Za-z0-9_]){_STRUCTURE}(?![A-Za-z0-9_])"', r'rf"(?<![A-Za-z0-9_]){_STRUCTURE}"',
     "By perm_slogan_two the slogan means nothing.", False),
    ("the verb", r"\bmeans\b(?! of\b(?! course\b))", r"\bmeans not a phrase\b", CLAIM, True),
    ("the plural of the verb", r"|\bmean (?:that|", r"|\bmean not a phrase (?:that|", "By perm_slogan the slogans mean the same.", True),
    ("the participle", r'r"|\bmeant\b|', r'r"|', "By perm_slogan it is not what was meant.", True),
    ("the noun", r"|\bmeaning(?:s|ful|less)?\b", "", "By perm_slogan the slogan has no meaning.", True),
    ("what a reader understands", r"underst(?:ands?|ood)\b", r"undrstands\b", "By perm_slogan it shows what each reader understands.", True),
    ("the eight words before understand", "{1,8}?underst", "{1,7}?underst",
     "By perm_slogan it shows what each of the three communities in the table understands.", True),
    ("the end after eight words", "{1,8}?underst", "{1,9}?underst",
     "By perm_slogan it shows what each of the three communities in the second table understands.", False),
    ("the exception for means of", r"\bmeans\b(?! of\b(?! course\b))", r"\bmeans\b", "By perm_slogan, by way of a means of three tables, none fits.", False),
    ("the exception for by no means", r"(?<!\bby no )", "", "By perm_slogan it is by no means trivial.", False),
    ("the denial", "and not any(map(_DENIES_MEANING.search, _joined(_unmarked(p.shown), _STRUCTURE_KEY)))", "", f"{CLAIM} {DENIAL}", False),
    ("that a reader sees the denial", "_DENIES_MEANING.search, _joined(_unmarked(p.shown), _STRUCTURE_KEY)", "_DENIES_MEANING.search, ways",
     "By perm_slogan the slogan means nothing. The theorem does <!-- x --> not say what <!-- y --> the slogan <!-- z --> means.", False),
    ("the words that end a denial", r"(?: (?!{_NO_SUBJECT}(?![\w-]))[^\s.,;:!?()]+){{1,6}}", r"(?: [^\s.,;:!?()]+){{1,6}}",
     f"{CLAIM} It does not say what is true or means.", True),
    ("the punctuation that ends a denial", r"[^\s.,;:!?()]+){{1,6}}", r"[^\s]+){{1,6}}",
     f"{CLAIM} It does not say what the sign shows; it means.", True),
    ("the paragraph with a mark in the name", 'if not (any(map(_CITES_STRUCTURE.search, p.ways)) or any(_STRUCTURE_LETTERS.search(_BETWEEN.sub("", s)) for s in p.split)):',
     "if not any(map(_CITES_STRUCTURE.search, p.ways)):", "By perm_<!-- x -->slogan the slogan means nothing.", True),
]


@pytest.mark.parametrize("what,old,new,text,bad", [w for w in WEAK if w[0] != "that a reader sees the denial"],
                         ids=[w[0] for w in WEAK if w[0] != "that a reader sees the denial"])
def test_a_weakened_rule_is_caught(what: str, old: str, new: str, text: str, bad: bool, tmp_path: Path) -> None:
    assert refused(text) == bad, what
    assert weakened(old, new, text, tmp_path) != bad, f"nothing here notices a rule without {what}"


def weakened(old: str, new: str, text: str, tmp_path: Path) -> bool:
    """Whether a copy of the rules with this change refuses the text."""
    src = RULES.read_text(encoding="utf-8")
    assert src.count(old) == 1, (src.count(old), old)
    sab = tmp_path / f"scope_rules_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, new), RULES), encoding="utf-8")
        return refused(text, rules=load(sab, f"scope_rules_{SBT}_sabotage_tmp"))
    finally:
        sab.unlink(missing_ok=True)
        sys.modules.pop(f"scope_rules_{SBT}_sabotage_tmp", None)


def test_a_rule_that_accepts_a_hidden_denial_is_caught(tmp_path: Path) -> None:
    _what, old, new, _text, _bad = next(w for w in WEAK if w[0] == "that a reader sees the denial")
    assert refused(HIDDEN) and not weakened(old, new, HIDDEN, tmp_path)
