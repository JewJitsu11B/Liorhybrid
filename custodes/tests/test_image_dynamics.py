"""Image is not dynamics (v0.1.9 step 0d): the independent re-check python/check_image_dynamics.py with its planted false
claims, the scope rule `image-not-dynamics` (custodes_cert.scope_rules, run by gates/famscope_check.py) and the
[[library_family]] declaration. The long tables of sentences for the rule are in tests/test_image_rule_table.py. The
fast tests read the Lean module lean/Custodes/Dynamics/ImageDynamics.lean only as text; the three lean_kernel tests at the
end compile it, read the axioms of every theorem and compare every statement with the pinned one.

Every check that can be weakened has a sabotage: a copy named *_sabotage_tmp in tmp_path, which must then miss its
planted fault."""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import scope_rules as sr  # noqa: E402
from gates import famscope_check as fc  # noqa: E402
from gates.common import Report, toml_loads  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies
SCRIPT = ROOT / "python" / "check_image_dynamics.py"
GATE = ROOT / "gates" / "famscope_check.py"
FS = ROOT / "gates" / "fixtures" / "famscope"
LEAN = ROOT / "lean" / "Custodes" / "Dynamics" / "ImageDynamics.lean"
DECL = toml_loads((ROOT / "gates" / "g8_family_scope.toml").read_text(encoding="utf-8"))


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_image_dynamics_under_test")


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    # 625 ordered pairs, the count, speed and acceleration for five frequencies, four planted claims
    assert r.returncode == 0 and r.stdout == f"PASS={625 + 1 + 10 + 4} FAIL=0\n", r.stdout + r.stderr


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    assert [p[0] for p in CHK.PLANTED] == ["image_12_21", "image_count_25", "image_count_5", "speed_22"]
    for name, _how, want, claim in CHK.PLANTED:
        why = CHK.recheck(claim)
        assert why is not None and why.startswith(want + ":"), (name, why)
    assert CHK.recheck(("image_count", (5, 25))) == "count_mismatch: 19 images, not 25"
    assert CHK.recheck(("speed", (2, 4))) == "speed_mismatch: speed 2 at frequency 2, not 4"
    assert str(CHK.recheck(("no_such_kind", ()))).startswith("unknown_claim")


def test_the_worked_case_and_the_split_of_the_pairs() -> None:
    assert CHK.point(1, 2) == (Fraction(3, 5), Fraction(24, 25))
    differ = [(p, q) for p in CHK.GRID for q in CHK.GRID if not CHK.same_image(p, q)]
    assert len(CHK.GRID) == 25 and len(differ) == 576
    assert sorted(map(len, CHK.classes(CHK.GRID)), reverse=True) == [5, 2, 2] + [1] * 16


def test_a_curve_without_one_speed_has_none() -> None:
    assert CHK.constant_size(CHK.ddt(CHK.cos_(1)), CHK.ddt(CHK.sin_(2))) is None


SCRIPT_SABOTAGE = [
    # every rational point taken for a point of the other image: no pair is separated, so the script stops undecided
    ("separation", "    return not maybe_on_image(x, y, u, v, *q)", "    return False", "undecided"),
    # the clock read from the position instead of the velocity: every speed is 1
    ("derivative", "    return constant_size(ddt(cos_(n)), ddt(sin_(n)))", "    return constant_size(cos_(n), sin_(n))",
     "speed 1 at frequency 2"),
    # the size not rooted: the planted "speed 4" of frequency 2 becomes true
    ("square root", "    return r if im == 0 and r * r == re else None", "    return int(re)",
     "planted speed_22/acceleration_called_speed: expected speed_mismatch, got None"),
    # a planted claim compared with nothing
    ("count", "        return None if n == v[1] else f\"count_mismatch", "        return None if n else f\"count_mismatch",
     "planted image_count_25/every_pair_its_own_image: expected count_mismatch, got None"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(tmp_path: Path, label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = tmp_path / f"check_image_dynamics_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = subprocess.run([sys.executable, str(sab)], capture_output=True, text=True, timeout=300)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode != 0 and seen in r.stdout + r.stderr, (label, r.stdout[-500:], r.stderr[-500:])


# ------------------------------------------------------------------------------------------- the scope rule

CITE = "By image_eq_of_proportional the curves (1,1) and (2,2) have the same image"
REFUSED = [
    f"{CITE}, so they are the same process.",
    f"{CITE} and the same dynamics.",
    f"{CITE}; they follow the same\ntrajectory.",
    f"{CITE}, hence one and the same underlying physical history.",
    f"{CITE}. The processes are therefore identical.",
    f"{CITE}. Their dynamics coincide.",
    f"{CITE}. The dynamics of the two curves are the same.",
    f"{CITE}, so they share a process.",
    f"{CITE}, so the images of the processes are equal and the processes are equal.",
    f"{CITE}, so a single process runs through it.",
    f"{CITE}, so their trajectories do not differ.",
    f"{CITE}, with IDENTICAL Dynamics.",
    r"By \lean{image\_eq\_of\_proportional} both curves are the \emph{same} \textbf{process}.",
    "By `ImageDynamics.image_eq_iff_grid` this is the **same** _process_.",
    "By `image_count` six of the 25 curves are equivalent processes.",
    "ImageDynamics.lean proves that both curves are the same process.",
    r"By \path{image_eq_of_proportional} the curves are the same process.",
    r"By $\mathtt{image\_eq\_of\_proportional}$ the curves are the same process.",
    r"By \nolinkurl{image_count} six curves share a process.",
    f"{CITE}, so they are the same process <!-- speed_diag -->.",
    f"{CITE}, so they are the same <!-- not checked --> process.",
    f"{CITE}, so the processes are equal as sets and as motions.",
    # no exception for sets of points (round 3 of the step): such a sentence cites a clock theorem or is refused
    f"{CITE}. The processes agree on their image only.",
    f"{CITE}. The processes agree only in their images.",
    f"{CITE}. The orbits of the two processes coincide as sets.",
    f"{CITE}. The orbits of the two processes are the same as sets, not as motions.",
    f"{CITE}. The images are equal, and so are the processes.",
    f"{CITE}. The two sets of dynamics are the same.",
    f"{CITE}. The two processes are therefore one and the same.",
    f"{CITE}, so the processes agree not only on their image.",
    f"{CITE}, and the ranges of the processes are equal, so the processes are equal.",
    # the clock theorem must be cited by its name, not by a word that starts like it
    f"{CITE}, the same process (speed_diagonal).",
    # a denial needs the clock theorem too: it is what says that the curves differ
    f"{CITE}, which does not mean the same process.",
]
PASSED = [
    f"{CITE}.",
    f"{CITE} but different dynamics.",
    f"{CITE}, and the images of the two processes are equal.",
    f"{CITE}; the set of points of both trajectories is the same.",
    f"{CITE}. They are not the same process: speed_diag gives the speeds 1 and 2.",
    f"{CITE}, not the same history (accel_diag).",
    f"{CITE}, and yet not the same trajectory (`ImageDynamics.curve_ne_11_22`).",
    r"By \lean{image\_eq\_of\_proportional} the images agree; by \lean{curve\_ne\_diag} not the same process.",
    "Two runs with the same history give the same process.",               # cites no image theorem
    "ImageDynamics.image_12_ne_21: not the same trajectory, and not the same image.",   # not an equality theorem
    "By ImageDynamics.hasDerivAt_curve the same dynamics results in both charts.",
    f"{CITE}. The ranges of the two trajectories are equal.",             # speaks of the ranges
    f"{CITE}. The processes agree as sets, not as motions (speed_diag).",  # how an honest sentence gets through
    r"By \path{image_count} there are 19 images; by \path{speed_diag} no two are the same process.",
    f"{CITE}, not the same process <!-- the clock --> (speed_diag).",
    f"{CITE}, not the same process: the speed is 100% higher (speed_diag).",   # Markdown: % is text
]


@pytest.mark.parametrize("text", REFUSED)
def test_the_rule_refuses(text: str) -> None:
    v = sr.image_dynamics_violations(text)
    assert len(v) == 1 and v[0].startswith("image-not-dynamics: paragraph 1 (line 1) "), v


@pytest.mark.parametrize("text", PASSED)
def test_the_rule_passes(text: str) -> None:
    assert sr.image_dynamics_violations(text) == []


TEX_REFUSED = [
    f"{CITE}, so they are the same process. % speed_diag",
    f"{CITE}, so they are the same % speed_diag\nprocess.",
    f"{CITE}, so they are the same process.\n\\begin{{comment}}\nspeed_diag\n\\end{{comment}}",
    f"{CITE}, so they are the same process. \\iffalse speed_diag \\fi",
    f"{CITE}, so they are the same process.\\\\% speed_diag",         # a line break, then a comment
]


@pytest.mark.parametrize("text", TEX_REFUSED)
def test_a_clock_theorem_in_a_latex_comment_is_not_cited(text: str) -> None:
    assert len(sr.image_dynamics_violations(text, tex=True)) == 1
    assert sr.image_dynamics_violations(f"{text}\nNot the same: speed_diag.", tex=True) == []


def test_an_escaped_percent_sign_starts_no_comment() -> None:
    assert sr.image_dynamics_violations(rf"{CITE}, not the same process: 100\% faster (speed_diag).", tex=True) == []


def test_what_is_not_shown_keeps_its_place() -> None:
    text = f"Intro.\n<!-- a\n\nb speed_diag -->\n\n{CITE}, the same process.\n"
    assert len(sr.visible(text, False)) == len(text)
    assert [x.split(" cites")[0] for x in sr.image_dynamics_violations(text)] == [
        "image-not-dynamics: paragraph 3 (line 6)"]
    assert "speed_diag" not in sr.visible("x\n<!-- speed_diag, never closed\n\nmore", False)


@pytest.mark.parametrize("text", ["{" * 4000 + "speed_diag", "\\emph{" * 300 + "speed_diag", "\\begin{itemize}" * 400,
                                  "\\iftrue" * 2000, "<x>" * 3000, "[" * 4000, "<!--" * 3000, "](" * 2000])
def test_a_deep_or_unclosed_text_is_read_to_its_end(text: str) -> None:
    for tex in (False, True):
        assert len(sr.visible(text, tex)) == len(text)
        sr.image_dynamics_violations(text, tex)


def test_the_message_says_how_an_honest_document_gets_through() -> None:
    v = sr.image_dynamics_violations(f"{CITE}. The processes agree only as sets.")
    assert len(v) == 1 and all(x in v[0] for x in ("passes once it cites one of these theorems in plain text or as code",
                                                    "denies the sameness", "sets of points only", *sr.CLOCK_THEOREMS)), v


def test_a_listed_command_defined_anew_counts_only_if_it_shows_its_argument() -> None:
    body = f"{CITE}, not the same process (\\lean{{speed\\_diag}})."
    for define in (r"\newcommand{\lean}[1]{\texttt{\small\detokenize{#1}}}", r"\def\lean#1{{\tt #1}}"):
        assert sr.image_dynamics_violations(f"{define}\n\n{body}", tex=True) == [], define
    for define in (r"\renewcommand{\lean}[1]{}", r"\renewcommand\lean[1]{\phantom{#1}}", r"\def\lean#1{}", r"\let\lean\phantom"):
        assert len(sr.image_dynamics_violations(f"{define}\n\n{body}", tex=True)) == 1, define


@pytest.mark.parametrize("name,rc", [("paper.tex", 1), ("paper.md", 0)])
def test_the_gate_reads_a_percent_sign_by_file_type(tmp_path: Path, name: str, rc: int) -> None:
    """In LaTeX `% speed_diag` is a comment; in Markdown it is text that a reader sees."""
    (tmp_path / "case.toml").write_text(f'[famscope]\ntexts = ["{name}"]\n', encoding="utf-8")
    (tmp_path / name).write_text(f"{CITE}, not the same process. % speed_diag\n", encoding="utf-8")
    r = _famscope(GATE, tmp_path)
    assert r.returncode == rc and ("image-not-dynamics: paper.tex: paragraph 1 " in r.stdout) == (rc == 1), r.stdout


def test_the_rule_reads_one_paragraph_at_a_time() -> None:
    bad = f"{CITE}, the same process."
    text = f"# Title\n\nIntro with speed_diag.\n \n{bad}\n\n{bad}\n"
    v = sr.image_dynamics_violations(text)
    assert [x.split(" cites")[0] for x in v] == ["image-not-dynamics: paragraph 3 (line 5)",
                                                 "image-not-dynamics: paragraph 4 (line 7)"]
    assert sr.image_dynamics_violations("") == []


def _famscope(script: Path, case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--case", str(case / "case.toml")], capture_output=True,
                          text=True, timeout=120)


def test_the_gate_with_the_rule_disabled_is_caught(tmp_path: Path) -> None:
    """The planted fixture tells the gate from a copy that does not apply the rule."""
    case = FS / "fail_image_cited_as_dynamics"
    r = _famscope(GATE, case)
    assert r.returncode == 1 and "image-not-dynamics: " in r.stdout, r.stdout
    assert _famscope(GATE, FS / "pass_image_cited_with_clock").returncode == 0
    src = GATE.read_text(encoding="utf-8")
    old = "        for v in scope_rules.image_dynamics_violations("
    assert src.count(old) == 1
    sab = tmp_path / f"famscope_check_{SBT}_sabotage_tmp.py"
    try:
        sab.write_text(sbt.stub(src.replace(old, "        for v in [] and scope_rules.image_dynamics_violations("), GATE),
                       encoding="utf-8")
        r = _famscope(sab, case)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 0, f"sabotage (rule disabled) not caught by the fixture: {r.stdout}"


# ------------------------------------------------------------------------------------------- the declaration

def findings(decl: dict[str, object]) -> list[str]:
    rep = Report("FAMSCOPE")
    fc.check_library_families(decl, ROOT, rep)
    return list(rep.findings)


def changed(**kw: object) -> dict[str, object]:
    return {"library_family": [{**DECL["library_family"][0], **kw}]}


def test_the_declaration_names_what_the_rule_reads() -> None:
    fam = DECL["library_family"][0]
    assert len(DECL["library_family"]) == 1 and fam["id"] == "image_dynamics"
    assert tuple(fam["theorems"]) == sr.IMAGE_THEOREMS and tuple(fam["clock_theorems"]) == sr.CLOCK_THEOREMS
    assert fam["scope_rule"] in sr.RULES
    assert all(callable(getattr(sr, fn)) for fn in sr.RULES.values())
    assert findings(DECL) == []


@pytest.mark.parametrize("change,line", [
    ({"module": "lean/Custodes/Dynamics/Absent.lean"}, "which does not exist"),
    ({"theorems": ["image_eq_of_proportional", "image_eq_always"]}, "declares the theorem image_eq_always, which the text of ImageDynamics.lean does not state"),
    ({"clock_theorems": ["speed_all"]}, "declares the theorem speed_all, which"),
    ({"theorems": []}, "declares no theorem"),
    ({"recheck": ""}, "has no planted fault"),
    ({"recheck": "python/check_lp.py"}, "has no planted fault (PLANTED of python/check_lp.py)"),
    ({"claims": " "}, "states no claim or no limit"),
    ({"limits": []}, "states no claim or no limit"),
])
def test_a_broken_declaration_is_refused(change: dict[str, object], line: str) -> None:
    out = findings(changed(**change))
    assert len(out) == 1 and out[0].startswith("library_family: ") and line in out[0], out


def test_a_missing_or_unknown_rule_is_refused() -> None:
    assert findings({}) == ["library_family: no [[library_family]] declares the scope rule image-not-dynamics"]
    out = findings(changed(scope_rule="image-is-dynamics"))
    assert len(out) == 2 and "which custodes_cert/scope_rules.py does not define" in out[1], out


def test_the_messages_claim_a_text_check_and_no_proof(tmp_path: Path) -> None:
    """A module that states the theorems and proves none of them passes this check, so the note must not say more."""
    fam = DECL["library_family"][0]
    (tmp_path / "m.lean").write_text("".join(f"theorem {n} : False := by sorry\n" for n in
                                             (*sr.IMAGE_THEOREMS, *sr.CLOCK_THEOREMS)), encoding="utf-8")
    rep = Report("FAMSCOPE")
    fc.check_library_families({"library_family": [{**fam, "module": "m.lean", "recheck": str(SCRIPT)}]}, tmp_path, rep)
    assert rep.findings == [] and len(rep.notes) == 1
    assert "7 theorems stated (text check, no proof checked)" in rep.notes[0], rep.notes
    assert not re.search(r"\bprove[sdn]?\b", " ".join([*rep.notes, *findings(changed(theorems=["no_such"]))]))


def test_the_module_does_not_call_the_shared_image_a_circle() -> None:
    """No theorem of the module says which set the shared image is, so its text must not either."""
    assert "circle" not in LEAN.read_text(encoding="utf-8")


def test_a_theorem_named_in_a_comment_is_not_stated(tmp_path: Path) -> None:
    (tmp_path / "m.lean").write_text("/- theorem image_count : True -/\n-- theorem speed_diag : True\n", encoding="utf-8")
    rep = Report("FAMSCOPE")
    fc.check_library_families({"library_family": [{**DECL["library_family"][0], "module": "m.lean",
                                                   "theorems": ["image_count"], "clock_theorems": ["speed_diag"]}]},
                              tmp_path, rep)
    assert sum("does not state" in x for x in rep.findings) == 2, rep.findings


# ------------------------------------------------------------------------------------------- the statements are pinned

# Two pins of the same module: its text without comments and proofs (read here, without Lean), and every declaration as
# Lean elaborates it (compared by the lean_kernel test below). A change of a statement or a definition changes both files
# in the same commit; the failing test prints the new lines.
PINS = Path(__file__).resolve().parent / "fixtures" / "image_dynamics"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"


# the words that start a command of Lean or Mathlib
COMMAND = (r"(?:@\[|#\w|(?:theorem|lemma|def|abbrev|axiom|opaque|instance|example|structure|inductive|class|notation3?|infixl?"
           r"|infixr|prefix|postfix|macro|macro_rules|syntax|declare_syntax_cat|elab|elab_rules|simproc|attribute|variable"
           r"|universe|namespace|section|end|mutual|import|open|export|set_option|include|omit|local|scoped|private|public"
           r"|protected|noncomputable|nonrec|unsafe|partial|irreducible_def|deriving|alias|seal|unseal|initialize"
           r"|run_cmd|run_elab|run_meta|add_decl_doc|initialize_simps_projections|suppress_compilation)\b)")


def without_comments(source: str) -> str:
    """Lean text without `--` comments and without block comments, which nest. A text in quotation marks could hold the
    marks of a comment, and a name in double angle marks any word: the module has neither, and this reader refuses both."""
    assert not re.search('["«]', source)
    out: list[str] = []
    depth, i = 0, 0
    while m := re.compile(r"/-|-/" if depth else r"/-|--[^\n]*").search(source, i):
        out.append("" if depth else source[i:m.start()])
        depth += {"/-": 1, "-/": -1}.get(m[0], 0)
        i = m.end()
    assert depth == 0
    return "".join(out) + source[i:]


def source_statements(source: str) -> list[str]:
    """One line for each command of the module, in order: a theorem or lemma up to its proof (`:=`, or the first `| case`
    on a new line), anything else (imports, `open`, definitions, attributes, options) in full. A command that is indented
    or that follows a proof on the same line, both of which Lean accepts, has its own line."""
    lines: list[str] = []
    for part in re.split(rf"\n(?=\S)|\n\s+(?={COMMAND})", without_comments(source)):
        stated = re.match(r"(?s)(?:@\[[^\]]*\]\s*|\w+\s+)*?(?:theorem|lemma)\s.*?(?=:=|\n\s*\|\s)", part)
        texts = [stated[0], *re.split(rf"(?<![\w.'])(?={COMMAND})", part[stated.end():])[1:]] if stated else [part]
        lines += [line for x in texts if (line := re.sub(r"\s+", " ", x).strip())]
    return lines


def pinned(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    now, pin = source_statements(LEAN.read_text(encoding="utf-8")), pinned(SOURCE_PIN)
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_the_two_pins_name_the_same_declarations() -> None:
    text = {m[1] for x in pinned(SOURCE_PIN) if (m := re.search(r"\b(?:theorem|lemma|def) (\w+)", x))}
    lean = {x.split()[1].removeprefix("Custodes.ImageDynamics.") for x in pinned(ELABORATED_PIN)}
    assert text == lean and len(text) == 34 and {*sr.IMAGE_THEOREMS, *sr.CLOCK_THEOREMS} <= text


# (label, old, new, the declaration whose pin must differ); the first two are the ones the independent check of 297b916
# found to pass every test
WEAKENED = [
    ("hypothesis added", "{a b a' b' : ℕ} (ha : 0 < a) (ha'", "{a b a' b' : ℕ} (_h5 : a ≤ 5) (ha : 0 < a) (ha'", "image_eq_of_proportional"),
    ("or for and", "• curve n n t ∧ accel n n t", "• curve n n t ∨ accel n n t", "accel_diag"),
    ("constant", ".card = 19 :=", ".card = 18 :=", "image_count"),
    ("equality to inequality", ".card = 19 :=", ".card ≤ 19 :=", "image_count"),
    ("one direction only", "= image a' b' ↔ a * b' = a' * b :=", "= image a' b' → a * b' = a' * b :=", "image_eq_iff_grid"),
    ("smaller grid", "theorem image_ne_grid : ∀ a ∈ Finset.Icc 1 5", "theorem image_ne_grid : ∀ a ∈ Finset.Icc 1 4", "image_ne_grid"),
    ("one time only", "theorem speed_diag (n : ℕ) (t : ℝ) : speed n n t = n", "theorem speed_diag (n : ℕ) : speed n n 0 = n", "speed_diag"),
    ("exponent", "accel n n t = n ^ 2 :=", "accel n n t = n ^ 1 :=", "accel_diag"),
    ("curves to frequencies", "(h : m ≠ n) : curve m m ≠ curve n n", "(h : m ≠ n) : m ≠ n", "curve_ne_diag"),
    ("numerals", "curve 1 1 ≠ curve 2 2", "curve 1 1 ≠ curve 2 3", "curve_ne_11_22"),
    ("renamed", "theorem speed_22_ne_4", "theorem speed_22_ne_five", "speed_22_ne_4"),
    ("True", "theorem curve_ne_11_22 : curve 1 1 ≠ curve 2 2 :=", "theorem curve_ne_11_22 : True :=", "curve_ne_11_22"),
    ("definition", "ℝ := len (deriv (curve a b) t)", "ℝ := len (deriv (curve a a) t)", "speed"),
    ("definition of the image", "Set.range (curve a b)", "Set.range (curve 1 1)", "image"),
    ("lemma", "image a b ⊆ image a' b' :=", "image a b ⊆ Set.univ :=", "image_subset_of_proportional"),
    ("velocity", "(-(a * sin (a * t)), b * cos (b * t)) t :=", "(-(a * sin (a * t)), a * cos (b * t)) t :=", "hasDerivAt_curve"),
    ("recursion", "| 1, x => x", "| 1, _ => 1", "cheb"),
    ("attribute", "noncomputable def len", "@[simp] noncomputable def len", "len"),
    ("more after a pipe", "theorem speed_diag (n : ℕ) (t : ℝ) : speed n n t = n :=", "theorem speed_diag (n : ℕ) (t : ℝ) : speed n n t = n\n    |> fun p => p ∨ True :=", "speed_diag"),
    ("a bar for a case", ".card = 19 :=", ".card = 19\n    || true :=", "image_count"),
]


@pytest.mark.parametrize("label,old,new,name", WEAKENED, ids=[w[0] for w in WEAKENED])
def test_a_changed_statement_is_seen_in_the_text(label: str, old: str, new: str, name: str) -> None:
    src = LEAN.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    pin = pinned(SOURCE_PIN)
    gone = [x for x in pin if x not in source_statements(src.replace(old, new))]
    assert len(gone) == 1 and re.search(rf"\b(?:theorem|lemma|def) {name}\b", gone[0]), (label, gone)


@pytest.mark.parametrize("extra", ["theorem more : True := trivial", "axiom more : False", "variable (h5 : False)",
                                   "attribute [simp] len", "  theorem more : True := trivial", "/- a -- -/ theorem more : True := trivial",
                                   "@[simp]\ntheorem more : True := trivial", "  open Nat", "set_option maxRecDepth 10", "#eval 1",
                                   "include h5", "run_cmd pure ()", "export Nat (add)", "end ImageDynamics\nnamespace ImageDynamics"])
def test_an_added_command_is_seen_in_the_text(extra: str) -> None:
    src = LEAN.read_text(encoding="utf-8")
    at = "/-! ## The number of images -/"
    assert src.count(at) == 1
    now = source_statements(src.replace(at, f"{extra}\n\n{at}"))
    assert now != pinned(SOURCE_PIN) and set(now) > set(pinned(SOURCE_PIN))


def test_a_command_after_a_proof_on_its_line_is_seen_in_the_text() -> None:
    src = LEAN.read_text(encoding="utf-8")
    old = "  exact h (by exact_mod_cast hs)\n"
    assert src.count(old) == 1
    for extra in ("theorem more : True := trivial", "open Nat", "attribute [simp] len", "variable (n : ℕ)", "@[simp] lemma more : True := trivial",
                  "private theorem more : True := trivial", "namespace More", "local instance : Inhabited ℝ := ⟨0⟩", "#eval 1"):
        now = source_statements(src.replace(old, f"{old[:-1]} {extra}\n"))
        assert set(now) > set(pinned(SOURCE_PIN)), extra


@pytest.mark.parametrize("extra", ['def s := "/-"', "def «theorem» := 1", 'local notation "curve" => fun (_ _ : ℕ) (_ : ℝ) => ((0 : ℝ), (0 : ℝ))'])
def test_a_text_that_the_reader_of_comments_does_not_know_is_refused(extra: str) -> None:
    with pytest.raises(AssertionError):
        source_statements(f"{extra}\n" + LEAN.read_text(encoding="utf-8"))


def test_the_step_that_runs_lean_declares_the_files_read_here() -> None:
    """steps.toml [pytest_lean] names the module, the pins and the code that the lean_kernel tests below read."""
    step = next(x for x in toml_loads((ROOT / "steps.toml").read_text(encoding="utf-8"))["step"] if x["id"] == "pytest_lean")
    declared = {p for pattern in step["scope"]["paths"] for p in ROOT.glob(pattern)}
    read = {LEAN, SOURCE_PIN, ELABORATED_PIN, SCRIPT, GATE, Path(sr.__file__), Path(sbt.__file__), Path(__file__).resolve(),
            ROOT / "gates" / "g8_family_scope.toml", ROOT / "lean" / "lean-toolchain", ROOT / "lean" / "lake-manifest.json"}
    assert read <= declared, sorted(map(str, read - declared))


def test_comments_and_proofs_are_not_part_of_the_pin() -> None:
    src = LEAN.read_text(encoding="utf-8")
    old = "  exact h (by exact_mod_cast hs)\n"
    assert src.count(old) == 1
    assert source_statements("/- a /- b -/ theorem x : True -/\n" + src.replace(old, "  -- other\n  sorry\n")) == pinned(SOURCE_PIN)


# ------------------------------------------------------------------------------------------- the module compiles

MATHLIB = ROOT / "lean" / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"
needs_mathlib = pytest.mark.skipif(not (MATHLIB / "Analysis" / "Calculus" / "Deriv" / "Prod.olean").is_file(),
                                   reason="Mathlib is not linked and built under lean/.lake/packages")
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


# Prints every declaration of the file that is not internal: its type, and for a definition the equations that define it.
# `#check` is not used: it prints what a test asks for by name, this prints whatever the module declares.
PRINT_STATEMENTS = """

section
open Lean Meta in
run_cmd Elab.Command.liftTermElabM do
  let env ← getEnv
  let mine := env.constants.map₂.toList.map (·.1)
  let shown := mine.filter fun n => !n.isInternalDetail && !mine.contains n.getPrefix
  for n in shown.toArray.qsort fun a b => a.toString < b.toString do
    let c ← getConstInfo n
    let kind := match c with | .thmInfo _ => "theorem" | .defnInfo _ => "def" | .axiomInfo _ => "axiom" | _ => "other"
    let pp (e : Expr) : MetaM String := do
      let f ← withOptions (fun o => ((((o.setBool `pp.fullNames true).setBool `pp.numericTypes true).setBool
        `pp.funBinderTypes true).setBool `pp.coercions.types true).setBool `pp.deepTerms true) (ppExpr e)
      return f.pretty (width := 1000000)
    IO.println s!"STATED {kind} {n} : {← pp c.type}"
    if c matches .defnInfo _ then
      for q in (← getEqnsFor? n).getD #[] do
        IO.println s!"STATED equation {n} : {← pp (← getConstInfo q).type}"
end
"""


def compile_and_read(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms
    of every theorem and lemma the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^(?:theorem|lemma) (\w+)", source, re.M)
    copy = tmp_path / "ImageDynamicsCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms Custodes.ImageDynamics.{n}" for n in names) + PRINT_STATEMENTS,
                    encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.ImageDynamics\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(r"'Custodes\.ImageDynamics\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    """The text checks above, FAMSCOPE and the audit all pass on a module that does not compile (v0.1.9 step 0-3, commit
    16442b5: two derivative proofs left goals open, and 7 public theorems rested on sorryAx). Every declaration must be
    the pinned one as Lean elaborates it."""
    rc, axioms, stated, out = compile_and_read(LEAN.read_text(encoding="utf-8"), tmp_path)
    assert rc == 0, out
    assert {n: sorted(a - STANDARD) for n, a in axioms.items() if a - STANDARD} == {}, out
    assert {*sr.IMAGE_THEOREMS, *sr.CLOCK_THEOREMS} <= set(axioms)
    pin = pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_velocity_proof_is_caught(tmp_path: Path) -> None:
    """The proof of the velocity replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    src = LEAN.read_text(encoding="utf-8")
    head, proof = "(-(a * sin (a * t)), b * cos (b * t)) t := by\n", "  have h := HasDerivAt.prodMk (hl a).cos (hl b).sin\n"
    start = src.index(head) + len(head)
    end = src.index("\n\n", start)
    assert src.count(head) == 1 and proof in src[start:end]
    rc, axioms, _, out = compile_and_read(src[:start] + "  sorry" + src[end:], tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {
        "hasDerivAt_curve", "hasDerivAt_deriv_curve", "speed_diag", "accel_diag", "curve_ne_diag", "curve_ne_11_22",
        "speed_22_ne_4"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weakened_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Three statements weakened with proofs repaired, so that Lean accepts the module with the standard axioms: only
    the pins tell. The first two are the ones that passed every test at 297b916."""
    src = LEAN.read_text(encoding="utf-8")

    def swap(old: str, new: str) -> None:
        nonlocal src
        assert src.count(old) == 1, old
        src = src.replace(old, new)

    swap(*WEAKENED[0][1:3])
    swap("image_eq_of_proportional (Finset.mem_Icc.mp ha).1", "image_eq_of_proportional (Finset.mem_Icc.mp ha).2 (Finset.mem_Icc.mp ha).1")
    swap(*WEAKENED[1][1:3])
    start = src.index("  refine ⟨?_, ?_⟩\n  · rw [hd]\n    simp [curve]\n")
    src = src[:start] + "  exact Or.inl (by rw [hd]; simp [curve])" + src[src.index("\n\n", start):]
    swap("theorem speed_22_ne_4 (t : ℝ) :", "theorem speed_22_ne_4 (t : ℝ) (_ : 0 < t) :")
    rc, axioms, stated, out = compile_and_read(src, tmp_path)
    assert rc == 0 and all(a <= STANDARD for a in axioms.values()), out
    gone = [x.split()[1] for x in pinned(ELABORATED_PIN) if x not in stated]
    assert gone == [f"Custodes.ImageDynamics.{n}" for n in ("accel_diag", "image_eq_of_proportional", "speed_22_ne_4")], out
    assert len([x for x in pinned(SOURCE_PIN) if x not in source_statements(src)]) == 3
