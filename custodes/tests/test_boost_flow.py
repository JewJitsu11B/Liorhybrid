"""Motion under a boost generator (v0.1.9 step PJ): the independent re-check python/check_boost_flow.py with its planted false
claims, and the statements of lean/Custodes/Algebra/BoostFlow.lean. The fast tests read the module only as text. The lean_kernel
tests at the end compile it, read the axioms of every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, and the reader of the script that of tests/test_legal_pairs.py;
their own tests are there, and they are loaded by path. A change of a statement or a definition changes both pin files in the same
commit. If only the hash in the last line of the text pin differs, a proof changed: read the diff of the module before the new hash
goes into the pin. If an entry of SCRIPT_PIN differs, read the diff of that part of the script first."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "python" / "check_boost_flow.py"
LEAN = ROOT / "lean" / "Custodes" / "Algebra" / "BoostFlow.lean"
SPACE = "Custodes.BoostFlow"
PINS = Path(__file__).resolve().parent / "fixtures" / "boost_flow"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_boost_flow_under_test")
LEGAL = load(Path(__file__).resolve().with_name("test_legal_pairs.py"), "script_reader_for_boost_flow")
PIN: ModuleType = LEGAL.PIN
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout == f"PASS={23 + 8} FAIL=0\n", r.stdout + r.stderr       # true claims, planted ones


REASONS = {"one_factor": "no_four_velocity", "norm_alone": "not_its_own_dagger", "sideways_a": "acceleration_is_larger",
           "boost_group": "rotation_left_over", "trace_forgotten": "norm_changes", "closure_unit": "norm_not_one",
           "two_transports": "legs_differ", "parabola": "off_the_parabola"}


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    assert {p[0]: p[2] for p in CHK.PLANTED} == REASONS and len(CHK.PLANTED) == len(REASONS)
    for name, _how, want, claim in CHK.PLANTED:
        why = CHK.recheck(claim)
        assert why is not None and why.startswith(want + ":"), (name, why)
    assert str(CHK.recheck("no_such_statement")).startswith("unknown_claim:")


def test_every_statement_of_the_script_is_claimed_or_planted() -> None:
    claimed, planted = set(CHK.CLAIMS), {p[3] for p in CHK.PLANTED}
    assert claimed | planted == set(CHK.STATEMENTS) and not claimed & planted and len(claimed) == len(CHK.CLAIMS) == 23


def test_a_comparison_sees_both_answers_and_a_list_needs_a_case() -> None:
    assert CHK.same("s", [(True, True, 0), (False, False, 1)]) is None
    assert CHK.same("s", [(True, False, 0)]) == "s: the sides are True and False for 0"
    assert CHK.same("s", [(False, True, 0)]) == "s: the sides are False and True for 0"
    for one in (True, False):
        assert str(CHK.same("s", [(one, one, 0)])).startswith("one_sided:")
    assert CHK.holds("h", [(True, 0)]) is None and CHK.holds("h", [(True, 0), (False, 1)]) == "h: 1"
    assert str(CHK.holds("h", [])).startswith("no_case:")


def test_worked_cases() -> None:
    """The sideways launch with p = 3/4 at a tau = 2 log 2, by hand: E = 2, e^(a tau) = 4."""
    e, p, g = Fraction(2), Fraction(3, 4), Fraction(5, 4)
    start = CHK.launch(p, g)
    two_sided = CHK.matrix(CHK.value(CHK.transport(CHK.half_flow(), start), e))
    assert two_sided == tuple(CHK.num(x) for x in (Fraction(5, 16), p, p, 5))
    one_sided = CHK.matrix(CHK.value(CHK.mul(CHK.flow(), start), e))
    assert one_sided == tuple(CHK.num(x) for x in (Fraction(5, 16), Fraction(3, 16), 3, 5))                # determinant 1, not Hermitian
    assert CHK.sideways_size(p, g, Fraction(2)) == CHK.num(Fraction(25, 4))                                # (2 * 5/4)^2
    assert CHK.height_and_time(Fraction(9), Fraction(1), e) == (Fraction(15, 8), 9 - Fraction(9, 8))        # sinh, 9 - (cosh - 1)
    assert CHK.matrix(CHK.mul(CHK.H, CHK.QI)) == ({}, CHK.num(1), CHK.num(1), {})
    assert CHK.matrix(CHK.mul(CHK.H, CHK.QJ)) == ({}, CHK.num(0, -1), CHK.num(0, 1), {})
    assert CHK.matrix(CHK.mul(CHK.H, CHK.QK)) == (CHK.num(1), {}, {}, CHK.num(-1))


# (label, old, new, what the output then says)
SCRIPT_SABOTAGE = [
    ("j k = -i", "plus(times(w, t), times(x, s), times(y, v), minus(times(z, u)))", "plus(times(w, t), times(x, s), minus(times(y, v)), times(z, u))",
     "hamilton"),
    ("h^2 = +1", "{m + n: (a * c - b * d, a * d + b * c)}", "{m + n: (a * c + b * d, a * d + b * c)}", "hamilton"),
    ("dagger without conjugation", "return biq(*(bar(c) for c in reverse(b)))", "return reverse(b)", "matrices"),
    ("dagger without reversion", "return biq(*(bar(c) for c in reverse(b)))", "return biq(*(bar(c) for c in b))", "matrices"),
    ("the invariant with a plus sign", "num(t * t - x * x - y * y - z * z)", "num(t * t + x * x - y * y - z * z)", "position"),
    ("generator upward", "return scale(num(-a), mul(H, QK))", "return scale(num(a), mul(H, QK))", "flow_laws"),
    ("propagator without the half", "def half_flow() -> Biq:\n    return boost(scale(num(-1), mul(H, QK)), 1)",
     "def half_flow() -> Biq:\n    return boost(scale(num(-1), mul(H, QK)), 2)", "flow_laws"),
    ("height without the start", "plus(cosh(2), num(-1))", "cosh(2)", "path_laws"),
    ("bound of fourth order halved", "a ** 3 * t ** 4 / 8", "a ** 3 * t ** 4 / 800", "newton"),
    ("a factor 2 lost in the law", "yield scale(num(2), ddt(u, a)) == add(mul(k, u), mul(u, dagger(k))), (n, v, a)",
     "yield ddt(u, a) == add(mul(k, u), mul(u, dagger(k))), (n, v, a)", "constant_generator"),
    ("the generator on one side", "yield scale(num(2), ddt(u, a)) == add(mul(k, u), mul(u, dagger(k))), (n, m, v, a)",
     "yield ddt(u, a) == mul(k, u), (n, m, v, a)", "varying_generator"),
    ("right factor not conjugated", "return mul(left, b, dagger(left))", "return mul(left, b, left)", "varying_generator"),
    ("one-sided without the part along j", "add(good, scale(times(num(p), s), QJ))", "good", "one_sided_launch"),
    ("acceleration a", "num(a * a * (1 + p * p)), (p, a)", "num(a * a), (p, a)", "sideways"),
    ("one trivial boost is not enough", "e == 1 or f == 1", "e == 1 and f == 1", "two_boosts_iff"),
    ("angle from the sum", "num(tanh[0] * tanh[1])", "num(tanh[0] + tanh[1])", "two_boosts_polar"),
    ("every closure is one", "times(norm(b), bar(norm(b))) == num(1), b)", "any(b), b)", "closure_iff"),
    ("the turn N not anti-Hermitian", "n = add(m, scale(num(-1), dagger(m)))", "n = add(m, dagger(m))", "closure_law"),
    ("the norm changes at half the rate", "times(num(2 * real(k[0])), norm(u))", "times(num(real(k[0])), norm(u))", "closure_law"),
    ("a comparison with one answer", "return None if len(seen) == 2 else f\"one_sided", "return None if len(seen) == 3 else f\"one_sided", "one_sided"),
    ("no claim decided", "return STATEMENTS[claim]() if", "return None if", "planted"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = sbt.outside("check_boost_flow")
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = subprocess.run([sys.executable, str(sab)], capture_output=True, text=True, timeout=300)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 1 and seen in r.stdout, (label, r.stdout[-1500:], r.stderr[-500:])


SCRIPT_PIN: list[str] = [*"""
Expr:bba6634db8fc ImportFrom:a6284e6d3d43 Import:9e77b3746ea0 ImportFrom:98ddac898c0f ImportFrom:5882ee98a533 ImportFrom:2b33eaea969e
Gauss:67d86487b3c9 Poly:564715f962a1 Biq:dd00a6e667cf Matrix:08368128bff1 Vector:06f9673ecbb7 npass+nfail:78f4e72f1a42 ok:2fda135b5ae8
clean:2b30cd1318c5 num:44c180ebeb4a plus:388187b1d7ee times:0ea26b8d3fe7 minus:b6c27c86c03f bar:8f405fdf5856 at:f5210b776b38
real:f0692634843a cosh:a68fa1ceb273 sinh:19cbe04bf0d7 biq:5493b62c8fa8 ONE:65a367ae2077 UNITS:142d695e9ded QI+QJ+QK:8b2110864799
H:6a7563fadee8 add:92282f1cab65 scale:3e261a409966 mul:5623802e6dca reverse:1467a9b45052 dagger:dcc4fe77b258 norm:4e50cc6db200
ddt:d4bb46fa465f value:d0990a107b4f pos:d33e4b79ea02 point:916d68f2521a matrix:d2babb7663c5 four_vector:fab54c3d1bcb
four_velocity:6b47e38eb4f5 transport:9038cda82d14 F:14fd56ca81b6 RATES:5b3232f41627 SPEEDS:bbcaf3fda165 VALUES:9bb60b7a88a9
AXES:96aaea07c829 STARTS:f6615c5017eb direction:38e251c3a480 boost:d95d4c1b1b94 generator:3299443f6134 flow:ee421f820c0b
half_flow:5e0fbb893d95 launch:29a358671cf5 path:e466a9e4b567 holds:5a1c92c76409 same:c44e82c836d4 hamilton:9b566e1e6e17
SMALL:1e10f368e875 SOME:6584bd869982 matrices:e2f29d27d392 position:d755f6abcf3d position_iff:9f68c58532be exponentials:5e26e33e7269
flow_laws:87898f8c899f path_laws:fdfeadef4270 height_and_time:16c8af460882 newton:830601b61c36 constant_generator:ce158b079374
varying:44672e61a798 varying_generator:d68aa722c870 three_conditions:50514695b51f closure:924c3d2b77ef closures:170a922ca8cd
closure_iff:d7e3997982a8 closure_hides_iff:4c18815f767f half_of:835404046e74 closure_law:337d8cb23c90 legs:f418b5cdccf5
two_legs:e518e8b66801 one_sided_iff:142a2b8e2762 one_sided_is_two_sided_iff:fde67df7a9ab one_sided_at_one_time:f7963fe7cd0a
one_sided_launch:4ff48d465c95 sideways_size:31a23b149975 sideways:592063d47470 two:62c56b8d19fe two_boosts_iff:778f6baced73
two_boosts_polar:3a8a42c3fd8d one_sided_fits_every_start:34532a8dc278 norm_one_is_enough:528e9dd0668d sideways_size_is_a:bb554eb6a128
boosts_form_a_group:e1d7e05c81e8 any_generator_keeps_the_norm:76903d16282f every_closure_is_a_four_velocity:63b84fd66b8f
legs_may_differ:37940c6a5f41 parabola_is_exact:c776734cf7c1 STATEMENTS:7bfeca5b6aa4 CLAIMS:4a692f6bb2aa recheck:8e0254701566
PLANTED:1849026e9156 main:9c1c2c40654b If:12c5c4b0d7c6
""".split()]


def test_every_part_of_the_script_is_the_pinned_one() -> None:
    now = LEGAL.definitions(SCRIPT.read_text(encoding="utf-8"))
    assert now == SCRIPT_PIN, {"new": [x for x in now if x not in SCRIPT_PIN], "gone": [x for x in SCRIPT_PIN if x not in now]}


@pytest.mark.parametrize("old,new", [("F(-5, 2)]", "F(5, 2)]"), ("AXES[:3], AXES[:3]", "AXES[:2], AXES[:2]"), ("SOME[3::29]", "SOME[3::290]")])
def test_a_list_of_cases_that_shrinks_is_seen_by_the_pin(old: str, new: str) -> None:
    """The script still passes after each of these."""
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1
    assert len([x for x in LEGAL.definitions(src.replace(old, new)) if x not in SCRIPT_PIN]) == 1


# ------------------------------------------------------------------------------------------- the text of the module

def lean_text() -> str:
    return LEAN.read_bytes().decode("utf-8")


def swapped(*pairs: tuple[str, str]) -> str:
    """The module's text with each first part, which stands in it once, replaced by the second."""
    src = lean_text()
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


def source_lines(source: str) -> list[str]:
    return [*PIN.source_statements(source), PIN.code_line(source)]


def pinned(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def names(lines: list[str]) -> list[str]:
    """What the text declares, by the lines of its pin."""
    return [m[1] for x in lines if (m := re.match(r"(?:theorem|lemma|def|abbrev) ([\w.']+)", x))]


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    now, pin = source_lines(lean_text()), pinned(SOURCE_PIN)
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def test_the_two_pins_name_the_same_declarations() -> None:
    text = names(pinned(SOURCE_PIN))
    lines = [x.replace(f"{SPACE}.", "", 1).split()[:2] for x in pinned(ELABORATED_PIN)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert lean == set(text) and len(text) == len(set(text)) and not [x for x in lines if x[0] == "axiom"]
    assert lean <= {name for kind, name in lines if kind == "explicit"}


def test_the_imports_are_narrow() -> None:
    imports = [x.removeprefix("import ") for x in pinned(SOURCE_PIN) if x.startswith("import ")]
    assert [x for x in imports if not x.startswith("Mathlib.")] == ["Custodes.Algebra.Lorentz"] and len(imports) > 1
    assert not {"Mathlib", "Mathlib.Tactic"} & set(imports)


# sentences of the head of the module that keep a premise or a limit in view; the pins leave comments out
SENTENCES = [
    "A projectile in free fall has proper acceleration 0.",
    "The Newtonian parabola is the limit of small velocity (`height_newton`); it is not itself an exponential flow of this kind.",
    "That the order of the steps matters for the transport is not curvature of spacetime.",
    "The rotation belongs to the space of velocities.",
    "Nothing here derives or tests a statement of the causal accumulation law.",
    "That such an `L` exists for a given `K` is a premise and is not proved here, and neither is an ordered exponential.",
    "For Hermitian `K` and `U₀` it is right at all times exactly when they commute",
    "for `a` other than 0 the position is its integral. For `a = 0` the formula of the position divides by 0 and is not the position.",
    "* Any four-velocity `U₀` as the start:",
    "For a constant `K` with `Re tr K = 0`, `constant_generator` solves this",
    "for `a`, `p` and `τ` above 0, `exp (τ K) U₀` with the sideways launch `U₀` has determinant 1 and is no four-velocity",
    "the proper acceleration of the sideways launch has the size `|a| √(1 + p ^ 2)`",
    "* A boost along `x` times a boost along `z` is a boost times a rotation",
    "Other pairs of axes are not treated.",
    "It does not fix an invertible carrier",
    "Two factors that are moved by different matrices of determinant 1 can fail to give a Hermitian product: `two_legs` is one example, "
    "and no statement about every such pair.",
    "that for an invertible `J` nothing else is lost are not new",
    "are not new: `born_left_congruence`, `born_right_unitary` and `closure_fibre` of `canonicalization/lean/CalChecks` say so already.",
    "with `L' = K L / 2`, `L 0 = 1` and `Re tr K = 0`",
]


@pytest.mark.parametrize("sentence", SENTENCES, ids=[s[:50] for s in SENTENCES])
def test_the_module_keeps_its_limits_and_premises(sentence: str) -> None:
    assert " ".join(lean_text().split("-/")[0].split()).count(sentence) == 1


# What the comment at a declaration says of its premises, or of what it is an example of. Without these words the sentence is false or
# says more than the theorem.
PREMISES = {
    "exp_hyperbolic": ["A generator with square 1"],
    "exp_circular": ["A generator with square -1"],
    "gen": ["downward for `a` above 0"],
    "traj": ["For `a` other than 0 the position", "For `a = 0` Lean's division by 0 gives 0", "is not the position"],
    "hasDerivAt_traj": ["For `a` other than 0"],
    "traj_eq_integral": ["For `a` other than 0", "the start plus the integral"],
    "height_newton": ["For `a` above 0"],
    "act_positive": ["for every `L` whose determinant is other than 0"],
    "act_isHermitian": ["Hermitian stays Hermitian."],
    "act_fourVelocity": ["for every `L` with `|det L| = 1`"],
    "pos_fourVelocity": ["with positive time and invariant 1"],
    "closure_eq_iff": ["for invertible `L` and `J₀`"],
    "two_legs": ["One example", "It is not so for every such pair."],
    "hasDerivAt_closure": ["an anti-Hermitian `N`"],
    "det_act_const_iff": ["For `L' = K L / 2`, `L 0 = 1` and a start of determinant 1"],
    "transport": ["`L' = K L / 2`, `L 0 = 1` and `Re tr K = 0` and every four-velocity `U₀`"],
    "det_transport": ["For `L' = K L / 2` with `tr K = 0`"],
    "det_half": ["when `tr K = 0`"],
    "constant_generator": ["with `Re tr K = 0`, and any four-velocity as the start"],
    "one_sided_right_iff": ["For Hermitian `K` and `U₀`"],
    "one_sided_eq_two_sided_iff": ["For Hermitian `K` and `U₀`"],
    "one_sided_isHermitian_iff": ["with a rate `a` other than 0 and a Hermitian start", "one time other than 0"],
    "counterexample": ["for `a`, `p` and `τ` above 0"],
    "sideways_acceleration": ["The square of its proper acceleration", "`|a| √(1 + p ^ 2)`", "For `a` and `p` other than 0"],
    "sideways_larger": ["For `a` above 0 and `p` other than 0"],
    "two_boosts_isHermitian_iff": ["the boost along `x` and the boost along `z`"],
    "wigner_small_step": ["if `dζ = sinh ξ dφ` is taken, which is not proved here"],
    "wigner": ["a boost along `x` and one along `z`"],
}


def comments(source: str) -> dict[str, str]:
    """The comment that stands directly at each declaration, on one line."""
    found = re.findall(r"/--((?:(?!-/).)*)-/\s*(?:theorem|lemma|def|abbrev) ([\w.']+)", source, re.S)
    return {name: " ".join(text.split()) for text, name in found}


@pytest.mark.parametrize("name", PREMISES)
def test_a_comment_names_the_premises_of_its_statement(name: str) -> None:
    said = comments(lean_text())[name]
    assert [x for x in PREMISES[name] if x not in said] == [], said


def test_every_statement_with_a_premise_on_a_number_or_a_determinant_is_in_the_list() -> None:
    """A theorem with a named hypothesis that ends in `≠ 0`, `= 0`, `= 1`, `= -1` or `.IsHermitian` or begins with `0 <` needs its words."""
    asks = set[str]()
    for name, head in re.findall(r"^theorem ([\w.']+)(.*?):=", PIN.without_comments(lean_text()), re.S | re.M):
        said = re.findall(r"\(h\w* : ((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)", head)
        if any(re.search(r"^0 < |≠ 0$|= -?[01]$|\.IsHermitian$", x) for x in said):
            asks.add(name)
    assert {"hasDerivAt_traj", "act_positive", "counterexample", "det_half", "one_sided_right_iff", "exp_circular"} <= asks
    assert sorted(asks - set(PREMISES)) == []


def test_a_comment_without_its_premise_is_seen() -> None:
    """The sentences of the first version: each one lacks words of the list."""
    for name, first in {"traj": "The position for a start at rest at the height `H`.", "hasDerivAt_traj": "Its derivative is the four-velocity.",
                        "act_positive": "Positive stays positive.",
                        "two_legs": "Two legs that are moved by different matrices of determinant 1: the determinant is 1, and the product is not Hermitian.",
                        }.items():
        old = re.compile(rf"/--(?:(?!-/).)*-/(?=\s*(?:theorem|def) {name}\b)", re.S)
        source, n = old.subn(lambda _: f"/-- {first} -/", lean_text())
        assert n == 1 and comments(source)[name] == first and any(x not in first for x in PREMISES[name])


# (label, old, new, the declaration whose line in the pin must differ)
WEAKENED = [
    ("k with the other sign", "def qk : M := !![-I, 0; 0, I]", "def qk : M := !![I, 0; 0, -I]", "qk"),
    ("one direction only", "(X : M) : X.IsHermitian ↔ ∃ t x y z : ℝ", "(X : M) : X.IsHermitian → ∃ t x y z : ℝ", "isHermitian_iff"),
    ("generator upward", "def gen (a : ℝ) : M := (-a) •", "def gen (a : ℝ) : M := a •", "gen"),
    ("the start forgotten", "traj H a τ i j = traj H a 0 i j + ∫", "traj H a τ i j = ∫", "traj_eq_integral"),
    ("no lower bound", "H - a * t ^ 2 / 2 ≤ z ∧ z ≤", "z ≤", "height_newton"),
    ("positivity left out", "Prop := U.IsHermitian ∧ Positive U ∧ U.det = 1", "Prop := U.IsHermitian ∧ U.det = 1", "FourVelocity"),
    ("right factor not conjugated", "def act (L U : M) : M := L * U * Lᴴ", "def act (L U : M) : M := L * U * L", "act"),
    ("the determinant only", "closure J = act L (closure J₀) ↔ ∃ V : M, V * Vᴴ = 1 ∧ J = L * J₀ * V := by",
     "closure J = act L (closure J₀) → ∃ V : M, J = L * J₀ * V := by", "closure_eq_iff"),
    ("legs without the determinant", "(L₁ * J₀ * (L₂ * J₀)ᴴ).det = 1 ∧ ¬", "¬", "two_legs"),
    ("the turn N left out", "• (K τ * J τ) + J τ * N τ) τ)", "• (K τ * J τ)) τ)", "hasDerivAt_closure"),
    ("only one direction for the trace", "(act (L τ) U₀).det = 1) ↔ ∀ τ", "(act (L τ) U₀).det = 1) → ∀ τ", "det_act_const_iff"),
    ("the generator 0 only", "(h0 : L 0 = 1)\n    (hK : ∀ τ, (K τ).trace.re = 0) {U₀ : M} (hU : FourVelocity U₀)",
     "(h0 : L 0 = 1)\n    (hK : ∀ τ, K τ = 0) {U₀ : M} (hU : FourVelocity U₀)", "transport"),
    ("propagator without the half", "def half (K : M) (τ : ℝ) : M := exp ((τ / 2) • K)", "def half (K : M) (τ : ℝ) : M := exp (τ • K)", "half"),
    ("commuting is enough", "(∀ τ : ℝ, (exp (τ • K) * U₀).IsHermitian) ↔ K * U₀ = U₀ * K := by",
     "K * U₀ = U₀ * K → (∀ τ : ℝ, (exp (τ • K) * U₀).IsHermitian) := by", "one_sided_right_iff"),
    ("the determinant left out", "(flow a τ * launch p).det = 1 ∧ ¬", "¬", "counterexample"),
    ("the rate as the acceleration", "-A.det = (((a * √(1 + p ^ 2)) ^ 2 : ℝ) : ℂ)", "-A.det = ((a ^ 2 : ℝ) : ℂ)", "sideways_acceleration"),
    ("one trivial boost is enough", "(boostX ξ * boostZ ζ).IsHermitian ↔ ξ = 0 ∨ ζ = 0", "(boostX ξ * boostZ ζ).IsHermitian ← ξ = 0 ∨ ζ = 0",
     "two_boosts_isHermitian_iff"),
    ("some matrix for the boost", "∃ B : M, FourVelocity B ∧ boostX ξ", "∃ B : M, boostX ξ", "wigner"),
]


@pytest.mark.parametrize("label,old,new,name", WEAKENED, ids=[w[0] for w in WEAKENED])
def test_a_changed_statement_is_seen_in_the_text(label: str, old: str, new: str, name: str) -> None:
    now = source_lines(swapped((old, new)))
    gone = [x for x in pinned(SOURCE_PIN)[:-1] if x not in now]
    assert len(gone) == 1 and names([x.removeprefix("noncomputable ") for x in gone]) == [name], (label, gone)


def test_an_added_command_or_an_open_proof_is_seen_in_the_text() -> None:
    end, pin = f"\nend\n\nend {SPACE}\n", pinned(SOURCE_PIN)
    for extra in ("axiom more : False", "theorem more : True := trivial", "attribute [simp] more"):
        assert extra.split(" :=")[0] in source_lines(swapped((end, f"\n{extra}\n{end}")))
    old = "theorem half_gen (a τ : ℝ) : half (gen a) τ = flow a (τ / 2) := "
    now = source_lines(swapped((f"{old}rfl", f"{old}sorry")))
    assert now[:-1] == pin[:-1] and now[-1] != pin[-1]


# ------------------------------------------------------------------------------------------- the module compiles

def read_by_lean(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used, those of its imports are) and returns Lean's exit
    code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    stated = re.findall(r"^(?:theorem|lemma) ([\w.']+)", source, re.M)
    copy = tmp_path / "BoostFlowCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms {SPACE}.{n}" for n in stated) + str(PIN.PRINT_STATEMENTS), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(rf"'{re.escape(SPACE)}\.([\w.']+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(rf"'{re.escape(SPACE)}\.([\w.']+)' does not depend on any axioms", out)}
    assert set(found) == set(stated) and len(stated) == len(set(stated)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The one time that is enough, left open: Lean only warns and exits 0, so the axioms of what rests on it must tell."""
    src = lean_text()
    start = src.index(":= by\n", src.index("theorem one_sided_isHermitian_iff"))
    rc, axioms, _, out = read_by_lean(src[:start] + ":= by\n  sorry" + src[src.index("\n\n", start):], tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {"one_sided_isHermitian_iff", "counterexample"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_a_weakened_statement_that_lean_accepts_is_caught(tmp_path: Path) -> None:
    """One direction of two equivalences, with the proofs repaired: only the pins tell."""
    forms = {
        "two_boosts_isHermitian_iff": ("(boostX ξ * boostZ ζ).IsHermitian ↔ ξ = 0 ∨ ζ = 0 := by",
                                       "ξ = 0 ∨ ζ = 0 → (boostX ξ * boostZ ζ).IsHermitian := Iff.mpr <| by"),
        "one_sided_eq_two_sided_iff": ("(∀ τ : ℝ, exp (τ • K) * U₀ = act (half K τ) U₀) ↔ K * U₀ = U₀ * K := by",
                                       "K * U₀ = U₀ * K → (∀ τ : ℝ, exp (τ • K) * U₀ = act (half K τ) U₀) := Iff.mpr <| by")}
    for name, change in forms.items():
        src = swapped(change)
        rc, axioms, stated, out = read_by_lean(src, tmp_path)
        assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
        gone = [x.split(" : ")[0] for x in pinned(ELABORATED_PIN) if x not in stated]
        assert gone == [f"{kind} {SPACE}.{name}" for kind in ("theorem", "explicit")], out
        assert names([x for x in pinned(SOURCE_PIN)[:-1] if x not in source_lines(src)]) == [name]
