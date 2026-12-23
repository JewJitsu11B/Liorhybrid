"""The error bound of a chain of stages (v0.1.9 step 6), lean/Custodes/Imaging/Stack.lean: its statements, its axioms and
the answers of its two checkers. The fast tests read the module only as text. The lean_kernel tests at the end compile it,
read the axioms of every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there
by path. A change of a statement or a definition changes both pin files in the same commit. If only the hash in the last
line of the text pin differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "lean" / "Custodes" / "Imaging" / "Stack.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "imaging_stack"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"


def load_readers() -> ModuleType:
    """A copy of tests/test_image_dynamics.py of its own, whose readers of the module's text (`lean_text`, `swapped`) read
    the module of this step."""
    path = Path(__file__).resolve().with_name("test_image_dynamics.py")
    spec = importlib.util.spec_from_file_location("pin_readers_for_imaging_stack", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    setattr(mod, "LEAN", LEAN)
    return mod


PIN = load_readers()
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


# ------------------------------------------------------------------------------------------- the text and its pin

def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert "namespace Custodes.Imaging" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def) (\w+)", x))]


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    lines = [x.replace("Custodes.Imaging.", "", 1).split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert lean == {*text, "boundQ.eq_def"}      # Lean makes the equation of the recursive definition
    assert len(text) == len(set(text)) == 25
    assert lean <= {name for kind, name in lines if kind == "explicit"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declarations whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts
# the module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, list[str], list[tuple[str, str]]]] = [
    ("runs that start alike", ["stack_bound", "stack_bound_on", "checkBound_sound"], [
        ("(h0 : dist (y 0) (x 0) ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)\n    (hL :", "(h0 : y 0 = x 0) (hd : 0 ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)\n    (hL :"),
        ("simpa using h0", "simpa [h0] using hd"),
        ("(h0 : dist (y 0) (x 0) ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)\n    (hxS :", "(h0 : y 0 = x 0) (hd : 0 ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)\n    (hxS :"),
        ("e L d₀ hx hy h0 hL0 (fun", "e L d₀ hx hy h0 hd hL0 (fun"),
        ("(h0 : dist (y 0) (x 0) ≤ (d₀ : ℝ))", "(h0 : y 0 = x 0)"),
        ("d₀ hx hy h0 hL0 hL he\n", "d₀ hx hy h0 (Rat.cast_nonneg.2 _hd) hL0 hL he\n")]),
    ("reached to not exceeded", ["stack_bound_attained"], [("      dist (y n) (x n) = d₀ *", "      dist (y n) (x n) ≤ d₀ *")]),
    ("no negative start", ["boundQ_cast"], [("theorem boundQ_cast (d₀ : ℚ) (e", "theorem boundQ_cast (d₀ : ℚ) (_h : 0 ≤ d₀) (e"),
                                            ("boundQ_cast d₀ (fun", "boundQ_cast d₀ _hd (fun")]),
    ("negative own errors", ["checkBound"], [(" && es.all (fun a => decide (0 ≤ a)) &&\n", " &&\n"),
                                             ("⟨⟨⟨⟨hl, _hd⟩, _⟩, hLs⟩, hU⟩", "⟨⟨⟨hl, _hd⟩, hLs⟩, hU⟩")]),
    ("no offset", ["stencil_dist_le", "checkFactor_sound"], [
        ("(c : Fin b → ℝ)\n    (u v", "(c : Fin b → ℝ) (_hc : c = 0)\n    (u v"),
        ("(σ : Fin b → Fin k.length → Fin a) (c : Fin b → ℝ)", "(σ : Fin b → Fin k.length → Fin a) (c : Fin b → ℝ) (hc : c = 0)"),
        ("(stencil_dist_le _ σ c u v)", "(stencil_dist_le _ σ c hc u v)")]),
    ("sign of the offset", ["stencil"], [("k j * v (σ p j) + c p", "k j * v (σ p j) - c p")]),
    ("sharp factor refused", ["checkFactor", "sharpen_factor"], [
        ("decide ((k.map (fun a => |a|)).sum ≤ L)", "decide ((k.map (fun a => |a|)).sum < L)"),
        (".sum ≤ L := of_decide_eq_true h", ".sum ≤ L := le_of_lt (of_decide_eq_true h)"),
        ("checkFactor [-1/2, 2, -1/2] 3 = true", "checkFactor [-1/2, 2, -1/2] 4 = true")]),
    ("strict row sums", ["affine_dist_le"], [("|A i j| ≤ L)", "|A i j| < L)"), ("(hA i) dist_nonneg", "(hA i).le dist_nonneg")]),
    ("a whole step", ["round_dist_le"], [("v ≤ 1 / 2 := by", "v ≤ 1 := by"),
                                         ("exact abs_sub_round (v p)", "exact (abs_sub_round (v p)).trans (by norm_num)")]),
    ("a jump of at most 1", ["round_jump"], [(": ℤ) : ℝ) = 1 ∧", ": ℤ) : ℝ) ≤ 1 ∧")]),
    ("only with a fixed point", ["postcomp_dist_le"], [("(φ : ℝ → ℝ) (hφ", "(φ : ℝ → ℝ) (_h0 : φ 0 = 0) (hφ")]),
    ("only ordered limits", ["clamp_nonexpansive"], [("(lo hi r q : ℝ) :", "(lo hi r q : ℝ) (_h : lo ≤ hi) :")]),
    ("another chain", ["stack_instance"], [("[1, 3, 1] 4 = true", "[1, 1, 1] 2 = true")]),
    ("refused for its length", ["stack_swapped_refused"], [("[1, 1, 3] 4 = false", "[1, 1] 4 = false")]),
    ("another number", ["stack_dropped_refused"], [("[1, 3] 4 = false", "[1, 3] 5 = false")]),
    ("another factor", ["sharpen_factor_refused"], [("-1/2] 1 = false", "-1/2] 2 = false")]),
    ("attained to at most", ["sharpen_attains"], [("ring8 0 0) = 3 := by", "ring8 0 0) ≤ 3 := by"),
                                                  ("refine dist_eq_of_attained _ _ _ (by norm_num) (fun p => ?_) 0 ?_",
                                                   "refine (dist_eq_of_attained _ _ _ (by norm_num) (fun p => ?_) 0 ?_).le")]),
    ("other neighbors", ["ring8"], [("(p.val + j.val + 7) % 8", "(p.val + j.val + 5) % 8")]),
    ("fields only", ["closed_form_succ"], [("[CommRing R]", "[Field R]")]),
    ("no distance 0", ["dist_eq_of_attained"], [("(hr : 0 ≤ r)", "(hr : 0 < r)"), ("(dist_pi_le_iff hr)", "(dist_pi_le_iff hr.le)")]),
]


def test_the_table_weakens_every_declaration() -> None:
    """All but `boundQ`: Lean itself refuses a change of its values, since `boundQ_cast` compares them with the real bound. The
    same values written in another way are no weaker statement; the text pin shows them all the same."""
    assert sorted(["boundQ", *(n for _, names, _ in WEAKENED for n in names)]) == sorted(stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("names,changes", [w[1:] for w in WEAKENED], ids=[w[0] for w in WEAKENED])
def test_a_weaker_statement_is_seen_in_the_text(names: list[str], changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now])) == sorted(names)


@pytest.mark.parametrize("old,new,names", [
    ("Ico (i + 1) n", "Ico i n", ["stack_bound", "stack_bound_on", "stack_bound_attained", "boundQ_cast"]),   # j >= i for j > i
    (" (hL0 : ∀ i < n, 0 ≤ L i)", "", ["stack_bound", "stack_bound_on"]),
    (" (hL : ∀ i, 0 ≤ L i)", "", ["stack_bound_attained"]),
    ("Ls.all (fun a => decide (0 ≤ a)) &&", "", ["checkBound"]),
    ("L k * boundQ", "boundQ", ["boundQ"]),
], ids=["own factor counted", "sign of L", "sign of L, attained", "sign of L, checked", "recurrence"])
def test_a_false_or_unproved_statement_is_seen_in_the_text(old: str, new: str, names: list[str]) -> None:
    """Each place in turn. A place inside a proof changes only the last line."""
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    seen: list[str] = []
    for m in re.finditer(re.escape(old), text):
        src = text[:m.start()] + new + text[m.end():]
        now = [*PIN.source_statements(src), PIN.code_line(src)]
        assert now[-1] != pin[-1]
        seen += stated_names([x for x in pin[:-1] if x not in now])
    assert seen == names


# ------------------------------------------------------------------------------------------- the module compiles

def read_by_lean(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms of
    every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    copy = tmp_path / "StackCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms Custodes.Imaging.{n}" for n in names) + PIN.PRINT_STATEMENTS, encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.Imaging\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(r"'Custodes\.Imaging\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(PIN.lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The end of the main proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = read_by_lean(PIN.swapped(("  exact key n le_rfl\n", "  sorry\n")), tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {"stack_bound", "stack_bound_on", "checkBound_sound"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = read_by_lean(src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = sorted(n for _, names, _ in WEAKENED for n in names)
    # `ring8._proof_1`, a side proof that Lean keeps apart, changes with `ring8`
    gone = {x.split()[1].removeprefix("Custodes.Imaging.").split(".")[0] for x in PIN.pinned(ELABORATED_PIN) if x not in stated}
    assert sorted(gone) == names, out
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# (claim, the answer of the checker): the numbers of the instance and of its faults, and what each condition refuses
ANSWERS = [
    ("checkBound (1/3) [1, 1/2, 1/2] [1, 3, 1] 5", True),         # with a start error
    ("checkBound 0 [1, 1/2, 1/2] [1, 1, 3] 5", True),             # what the swapped chain has
    ("checkBound 0 [1, 1/2] [1, 3] (7/2)", True),                 # what the shortened chain has
    ("checkBound 0 [1, 0] [1, 1] 1", True),                       # sharpening declared with factor 1 ...
    ("checkBound 0 [1, 0] [1, 3] 3", True),                       # ... and with its own
    ("checkBound 2 [] [] 2", True),                               # no stage: the start error
    ("checkBound 0 [1, 1/2, 1/2] [1, 3, 1] 5", False),            # the factor of a stage applied to its own error
    ("checkBound 0 [1, 1/2, 1/2] [1, 3, 1] (39/10)", False),      # too small
    ("checkBound 0 [1, 1/2, 1/2] [1, 3] 4", False),               # a factor is missing (as 0 the bound would be 1/2)
    ("checkBound 0 [1, 1/2, 1/2] [1, 3] (1/2)", False),
    ("checkBound (-1) [] [] (-1)", False),                        # a negative start error, own error and factor
    ("checkBound 0 [-1] [1] (-1)", False),
    ("checkBound 1 [1] [-1] 0", False),                           # the case that needs 0 <= L: the distance is 1
    ("checkFactor [1/4, 1/2, 1/4] 1", True),
    ("checkFactor [1/4, 1/2, 1/4] (99/100)", False),
    ("checkFactor [-1/2, 2, -1/2] (299/100)", False),
    ("checkFactor [] 0", True),
]
# one chain on the real numbers meets every hypothesis of `checkBound_sound` with the numbers of the instance, and its final
# distance is the bound: the theorem is not true for want of a case
A_CHAIN = """
namespace Custodes.Imaging
noncomputable def run (i : ℕ) : ℝ := ((([0, 1, 7/2, 4] : List ℚ).getD i 0 : ℚ) : ℝ)
noncomputable def own (i : ℕ) : ℝ := ((([1, 1/2, 1/2] : List ℚ).getD i 0 : ℚ) : ℝ)
noncomputable def factor (i : ℕ) : ℝ := ((([1, 3, 1] : List ℚ).getD i 0 : ℚ) : ℝ)
theorem in_reach : dist (run 3) 0 ≤ ((4 : ℚ) : ℝ) :=
  checkBound_sound (X := fun _ => ℝ) stack_instance (fun i v => factor i * v) (fun i v => factor i * v + own i)
    (fun _ => 0) run (fun i _ => by simp)
    (fun i hi => by
      have hi : i < 3 := hi
      interval_cases i <;> norm_num [run, own, factor])
    (by simp [run])
    (fun i hi => by
      have hi : i < 3 := hi
      interval_cases i <;> norm_num [run, factor, Real.dist_eq])
    (fun i hi => by
      have hi : i < 3 := hi
      interval_cases i <;> norm_num [own, Real.dist_eq])
theorem reached : dist (run 3) 0 = 4 := by norm_num [run, Real.dist_eq]
end Custodes.Imaging
"""


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_gives_the_answers_and_refuses_the_opposite_ones(tmp_path: Path) -> None:
    lines = [f"example : Custodes.Imaging.{claim} = {str(right == says).lower()} := by decide +kernel"
             for right in (True, False) for claim, says in ANSWERS]
    copy = tmp_path / "Answers.lean"
    text = "import Mathlib.Tactic.IntervalCases\n" + PIN.lean_text() + A_CHAIN
    copy.write_text(text + "\n".join(lines) + "\n#print axioms Custodes.Imaging.in_reach\n#print axioms Custodes.Imaging.reached\n",
                    encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    first = text.count("\n") + 1 + len(ANSWERS)          # the line of the first opposite answer
    wrong = [int(x) for x in re.findall(r"Answers\.lean:(\d+):\d+: error", r.stdout)]
    assert wrong == list(range(first, first + len(ANSWERS))), r.stdout + r.stderr
    axioms = re.findall(r"'Custodes\.Imaging\.(\w+)' depends on axioms: \[([^\]]*)\]", r.stdout)
    assert [n for n, _ in axioms] == ["in_reach", "reached"], r.stdout
    assert all(set(re.split(r",\s*", a)) <= PIN.STANDARD for _, a in axioms), r.stdout
