"""Image is not dynamics (v0.1.9 step 0d): the independent re-check python/check_image_dynamics.py with its planted false
claims, the scope rule `image-not-dynamics` (custodes_cert.scope_rules, run by gates/famscope_check.py) and the
[[library_family]] declaration. The fast tests read the Lean module lean/Custodes/Dynamics/ImageDynamics.lean only as
text; the two lean_kernel tests at the end compile it and read the axioms of every theorem.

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
    # the sentence itself says that only the set of points agrees
    f"{CITE}. The processes agree on their image only.",
    f"{CITE}. The processes agree only in their images.",
    f"{CITE}. The ranges of the two trajectories are equal.",
    f"{CITE}. The orbits of the two processes coincide as sets.",
    f"{CITE}. The orbits of the two processes are the same as sets, not as motions.",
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


def test_blanked_comments_keep_every_line_and_paragraph() -> None:
    text = f"Intro.\n<!-- a\n\nb speed_diag -->\n\n{CITE}, the same process.\n"
    assert len(sr.visible(text, False)) == len(text) and sr.visible(text, False).count("\n") == text.count("\n")
    assert [x.split(" cites")[0] for x in sr.image_dynamics_violations(text)] == [
        "image-not-dynamics: paragraph 3 (line 6)"]
    assert "speed_diag" not in sr.visible("x\n<!-- speed_diag, never closed\n\nmore", False)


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


def test_the_lean_module_refutes_the_same_four_claims() -> None:
    src = re.sub(r"\s+", " ", LEAN.read_text(encoding="utf-8"))
    assert "theorem image_count : (grid.image fun p => image p.1 p.2).card = 19 :=" in src
    for stated in ("theorem image_12_ne_21 : image 1 2 ≠ image 2 1 :=",
                   "theorem image_count_ne_25 : (grid.image fun p => image p.1 p.2).card ≠ 25 :=",
                   "theorem image_count_ne_5 : (grid.image fun p => image p.1 p.2).card ≠ 5 :=",
                   "theorem speed_22_ne_4 (t : ℝ) : speed 2 2 t ≠ 4 :="):
        assert stated in src, stated


# ------------------------------------------------------------------------------------------- the module compiles

MATHLIB = ROOT / "lean" / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"
needs_mathlib = pytest.mark.skipif(not (MATHLIB / "Analysis" / "Calculus" / "Deriv" / "Prod.olean").is_file(),
                                   reason="Mathlib is not linked and built under lean/.lake/packages")
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


def compile_and_read_axioms(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms
    of every theorem and lemma the source states, and the output."""
    names = re.findall(r"^(?:theorem|lemma) (\w+)", source, re.M)
    copy = tmp_path / "ImageDynamicsCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms Custodes.ImageDynamics.{n}" for n in names) + "\n", encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.ImageDynamics\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(r"'Custodes\.ImageDynamics\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    """The text checks above, FAMSCOPE and the audit all pass on a module that does not compile (v0.1.9 step 0-3, commit
    16442b5: two derivative proofs left goals open, and 7 public theorems rested on sorryAx)."""
    rc, axioms, out = compile_and_read_axioms(LEAN.read_text(encoding="utf-8"), tmp_path)
    assert rc == 0, out
    assert {n: sorted(a - STANDARD) for n, a in axioms.items() if a - STANDARD} == {}, out
    assert {*sr.IMAGE_THEOREMS, *sr.CLOCK_THEOREMS} <= set(axioms)


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_velocity_proof_is_caught(tmp_path: Path) -> None:
    """The proof of the velocity replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    src = LEAN.read_text(encoding="utf-8")
    head, proof = "(-(a * sin (a * t)), b * cos (b * t)) t := by\n", "  have h := HasDerivAt.prodMk (hl a).cos (hl b).sin\n"
    start = src.index(head) + len(head)
    end = src.index("\n\n", start)
    assert src.count(head) == 1 and proof in src[start:end]
    rc, axioms, out = compile_and_read_axioms(src[:start] + "  sorry" + src[end:], tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {
        "hasDerivAt_curve", "hasDerivAt_deriv_curve", "speed_diag", "accel_diag", "curve_ne_diag", "curve_ne_11_22",
        "speed_22_ne_4"}, out
