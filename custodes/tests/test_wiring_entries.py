"""The entries that wire a new part into the shared lists (v0.1.9 step 13a): the families that `api search --family` offers, the corpus
folders that the Z3 sweep reads, the imports of lean/Custodes.lean, and the files that a step names in its scope. An entry that is
missing there makes a run smaller and leaves it green, so each is asked for here by name.

A later part adds its rows to FAMILIES, SWEPT, IMPORTED and SCOPES. Beside the rows, the families, folders and modules are read from
the tree, so that a new one without its entry is noticed as well. Only the lists are read: no Lean runs, and no certificate is
decided. The list of folders stands in tools/independent/z3_certs.py, which imports z3, so z3 has to be installed.

Each check is a function over the list it reads, and is tried here on that list with one entry taken out, for every row."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]
from custodes_cert import api, emit, runner, selftest, specs_imaging  # noqa: E402
from gates.g8_scope import Z3_FAMILIES  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the suite itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("needs Python 3.11+ (tomllib)")

CORPUS = ROOT / "python" / "corpus"
LEAN = ROOT / "lean"

# the choices of `api search --family` that a part brings; F2-evo and IMG are families of certificate kinds, the others are library families
FAMILIES = ("semiotics_readings", "semiotics_histories", "semiotics_signaling", "F2-evo", "shortest_path",
            "games_perfect", "games_repeated", "IMG")
# folders of python/corpus whose certificates the Z3 sweep decides
SWEPT = ("signaling", "heldout", "evolution", "exposure", "imaging", "imaging_budget", "imaging_decision")
# certificate kinds whose planted faults (python/faults) the Z3 sweep decides as well
FAULTS_SWEPT = ("Q.game_ess", "Q.game_not_ess", "Q.game_potential", "Q.game_no_potential", "Q.img_stack", "Q.img_grid")
# modules that lean/Custodes.lean imports itself
IMPORTED = ("Custodes.Semiotics.Readings", "Custodes.Semiotics.Histories", "Custodes.Games.Signaling",
            "Custodes.Games.Evolution", "Custodes.Games.Potential", "Custodes.Optimization.ShortestPath", "Custodes.Games.Perfect", "Custodes.Games.Repeated",
            "Custodes.Legal.Challenge", "Custodes.Legal.Evidence", "Custodes.Legal.Custody", "Custodes.Legal.Testimony", "Custodes.Legal.Causation",
            "Custodes.Legal.Appeal", "Custodes.Legal.Burden",
            "Custodes.Imaging.Stack", "Custodes.Imaging.Grid", "Custodes.Imaging.Tile", "Custodes.Imaging.Verdict",
            "Custodes.Imaging.Compose", "Custodes.Imaging.Budget", "Custodes.Imaging.Loop",
            "Custodes.Algebra.BoostFlow")
# step of steps.toml -> paths of its scope
SCOPES: dict[str, tuple[str, ...]] = {
    "z3": (
        "python/corpus/signaling/*.json", "python/corpus/heldout/*.json", "python/corpus/evolution/*.json", "python/corpus/exposure/*.json",
        "python/custodes_cert/selftest_certs/game_ess.json", "python/custodes_cert/selftest_certs/game_not_ess.json",
        "python/custodes_cert/selftest_certs/game_potential.json", "python/custodes_cert/selftest_certs/game_no_potential.json",
        "python/corpus/imaging/*.json", "python/corpus/imaging_budget/*.json", "python/corpus/imaging_decision/*.json",
        "python/custodes_cert/selftest_certs/img_stack.json", "python/custodes_cert/selftest_certs/img_grid.json",
    ),
    "pytest_scripts": (
        "python/corpus/readings/*.meta.toml", "python/corpus/histories/*.meta.toml",
        "python/corpus/signaling/*.json", "python/corpus/signaling/*.meta.toml",
        "python/gen_readings.py", "python/gen_histories.py", "python/gen_signaling_corpus.py",
        "python/corpus/evolution/*", "python/faults/evolution/*", "python/gen_evolution_corpus.py",
        "python/corpus/heldout/*.json", "python/corpus/heldout/*.meta.toml", "python/gen_heldout_corpus.py",
        "python/corpus/exposure/*.json", "python/corpus/exposure/*.meta.toml", "python/gen_exposure_corpus.py",
        "tools/imaging/*", "docs/imaging/REQUIREMENTS.md", "python/corpus/imaging/*", "python/faults/imaging/*", "python/gen_imaging_corpus.py",
        "python/corpus/imaging_budget/*.json", "python/corpus/imaging_budget/*.meta.toml", "python/gen_imaging_budget_corpus.py",
        "python/corpus/imaging_decision/*.json", "python/corpus/imaging_decision/*.meta.toml", "python/gen_imaging_decision_corpus.py",
    ),
    "pytest_lean": (
        "lean/Custodes/Semiotics/Readings.lean", "lean/Custodes/Semiotics/Histories.lean", "lean/Custodes/Games/Signaling.lean",
        "lean/Custodes/Algebra/NonAbelian.lean", "lean/Custodes/Algebra/NonAbelianExamples.lean",
        "tests/fixtures/readings/*.txt", "tests/fixtures/histories/*.txt", "tests/fixtures/signaling/*.txt",
        "python/check_readings.py", "python/check_histories.py", "python/check_signaling.py",
        "python/gen_readings.py", "python/gen_histories.py", "python/gen_signaling_corpus.py",
        "python/corpus/readings/*.meta.toml", "python/corpus/histories/*.meta.toml",
        "python/corpus/signaling/*.json", "python/corpus/signaling/*.meta.toml",
        "lean/Custodes/Games/Evolution.lean", "lean/Custodes/Games/Potential.lean", "tests/fixtures/evolution/*",
        "python/check_evolution.py", "python/gen_evolution_corpus.py", "python/corpus/evolution/*", "python/faults/evolution/*",
        "lean/Custodes/Optimization/ShortestPath.lean", "lean/Custodes/Games/Perfect.lean", "lean/Custodes/Games/Repeated.lean",
        "tests/fixtures/heldout/*.txt", "python/check_heldout.py", "python/gen_heldout_corpus.py",
        "python/corpus/heldout/*.json", "python/corpus/heldout/*.meta.toml",
        "python/check_exposure.py", "python/gen_exposure_corpus.py", "python/corpus/exposure/*.json", "python/corpus/exposure/*.meta.toml",
        "lean/Custodes/Legal/*.lean", "tests/fixtures/legal_pairs/*.txt", "python/check_legal_pairs.py",
        "lean/Custodes/Imaging/*.lean", "lean/Custodes/Algebra/Gluing.lean", "tests/fixtures/imaging_stack/*.txt", "tests/fixtures/imaging_kernel/*.txt",
        "tests/fixtures/imaging_compose/*.txt", "tests/fixtures/imaging_budget/*.txt", "tests/fixtures/imaging_loops/*.txt",
        "python/check_imaging_specs.py", "python/gen_imaging_corpus.py", "python/corpus/imaging/*", "python/faults/imaging/*",
        "python/check_imaging_budget.py", "python/gen_imaging_budget_corpus.py", "python/corpus/imaging_budget/*.json",
        "python/check_imaging_loops.py", "python/gen_imaging_decision_corpus.py", "python/corpus/imaging_decision/*.json",
        "lean/Custodes/Algebra/BoostFlow.lean", "lean/Custodes/Algebra/Lorentz.lean", "lean/Custodes/Algebra/Pauli.lean", "lean/Custodes/Matrix/Transport.lean", "lean/Custodes/Matrix/Basic.lean", "lean/Custodes/Scalar/QI.lean", "tests/fixtures/boost_flow/*.txt", "python/check_boost_flow.py",
    ),
    "beartype": ("python/gen_readings.py", "python/check_evolution.py", "python/gen_evolution_corpus.py",
                 "python/custodes_cert/evolution.py", "python/custodes_cert/specs_evolution.py", "tools/audit/feature_audit.py",
                 "python/custodes_cert/imaging.py", "python/custodes_cert/specs_imaging.py", "python/custodes_cert/imaging_rules.py",
                 "python/check_imaging_specs.py", "python/gen_imaging_corpus.py", "tools/imaging/gen_slides.py", "tools/imaging/readers.py",
                 "tools/imaging/preflight_imaging.py", "tools/imaging/measure.py", "tools/imaging/run_corpus.py"),
    "mutmut": ("python/custodes_cert/evolution.py", "python/custodes_cert/specs_evolution.py", "python/custodes_cert/specs_imaging.py", "python/custodes_cert/imaging.py", "python/custodes_cert/imaging_rules.py"),
}
# family of certificate kinds -> the modules whose planted changes the audit counts for it (tools/audit/checker_modules.toml)
CHECKERS = {"F2-evo": ["custodes_cert.evolution", "custodes_cert.specs_evolution"],
            "IMG": ["custodes_cert.imaging", "custodes_cert.specs_imaging"]}
# library family -> hash of its whole entry in gates/g8_family_scope.toml: its module, theorems, claim, limits and reason. No other
# check reads the words of a claim or a limit. If only a hash differs here, read the entry against its module before the new one is put in
DECLARED = {
    "image_dynamics": "a326e4d88584d812",
    "semiotics_readings": "800f571b10d5d584",
    "semiotics_histories": "a797a1e7a67ee67e",
    "semiotics_signaling": "eaa0106763d4fdf5",
    "shortest_path": "0b8f53caaf7f685c",
    "games_perfect": "6e2566eaa2a372b5",
    "games_repeated": "db70c24ac2b951be",
    "legal_challenge": "2f122a11ffcc7234",
    "legal_evidence": "078142fc0d14a330",
    "legal_custody": "a4143b7655a307a9",
    "legal_testimony": "ca1f4f0623489855",
    "legal_causation": "c6ca88a16cf0f087",
    "legal_appeal": "5d5ae6a06327df3e",
    "legal_burden": "45106c0a5dd296e8",
    "imaging_budget": "995132d8da7db779",
    "imaging_loops": "c6e00bf1b959c88f",
    "boost_flow": "8b034d48e29e92c6",
}
# text that no other check reads -> its hash, for what steps LG and 5 to 13b brought: titles, descriptions, reasons, limits, conditions. If
# only a hash differs here, read the text against what it speaks of before the new one is put in
READ: dict[str, str] = {
    "family imaging": "2810381d01b5550f",
    "step z3": "02589c1f65beaf71",
    "step imaging": "4bd8c1a47b1e70d9",
    "page of requirements": "77ef19c63bbc40cb",
    "planted changes of the Rust re-check": "26e8afa51a9f56fc",
    "tool imaging": "aac9ed38fb4f4da0",
    "baseline legal_pairs": "6a948a5d74d8b745",
    "baseline imaging": "0062942a807a8203",
    "baseline imaging_specs": "39c62c200e788b38",
    "baseline imaging_budget": "7a9e4b8c7f58b7c0",
    "baseline imaging_loops": "46ca05ee4565326a",
    "not in the paper legal_pairs": "8558cdba1461d83f",
    "not in the paper imaging": "215d578fe95a109a",
    "not in the paper imaging_specs": "e2b972614783e4dc",
    "not in the paper imaging_budget": "e2b972614783e4dc",
    "not in the paper imaging_loops": "af361f4526c6ad86",
    "lean tests test_imaging_stack.py": "a367a88ce739fdac",
    "lean tests test_imaging_specs.py": "cc2b78d6786d72e0",
    "lean tests test_legal_pairs.py": "ad773fd7e52a7990",
    "lean tests test_imaging_rules.py": "616780762dd25e53",
    "lean tests test_imaging_budget.py": "317b1c049721ad64",
    "lean tests test_imaging_loops.py": "b1ecf4e5007643a6",
    "conditions Q.img_grid": "0fa81b08509ca71d",
    "conditions Q.img_stack": "a8d822d67f85da4c",
    "planted faults of the sweep": "074afb0e21e66302",
    "changes that are no faults": "6ef5f2619364ed7c",
}
SCOPE_ROWS = [(step, path) for step, paths in SCOPES.items() for path in paths]


def without(entries: Iterable[str], gone: str) -> list[str]:
    left = list(entries)
    left.remove(gone)
    return left


# ------------------------------------------------------------------------------------------- api search --family

def family_of(sidecar: dict[str, str]) -> str:
    """Named in the sidecar of a library family, given by the kind for a certificate."""
    return sidecar.get("family") or api.family(sidecar.get("spec_id", ""))


def families_not_offered(offered: Collection[str]) -> list[str]:
    """Families of the table, and those of the corpus as `search` reads them, that are no choice."""
    sides = [c["sidecar"] for c in api.corpus_entries()]
    used = {family_of(s) for s in sides}
    return sorted((used | set(FAMILIES)) - set(offered))


def test_every_family_of_the_corpus_is_a_choice_of_search() -> None:
    assert families_not_offered(api.FAMILIES) == []


@pytest.mark.parametrize("family", FAMILIES)
def test_a_family_that_is_no_choice_is_noticed(family: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    word = {"F2-evo": "game", "IMG": "stage"}.get(family, family)       # a word that stands in the sidecars
    argv = ["search", word, "--kind", "corpus", "--family", family]
    found = api.dispatch(argv)["data"]["results"]
    assert found and {family_of(h["sidecar"]) for h in found} == {family}
    less = without(api.FAMILIES, family)
    assert families_not_offered(less) == [family]
    monkeypatch.setattr(api, "FAMILIES", tuple(less))
    assert api.main(argv) == 2 and "invalid choice" in capsys.readouterr().err


def test_every_choice_of_search_is_explained() -> None:
    said = str(api.family.__doc__)
    assert "IMG imaging (chains of image stages, tile grids)" in said
    assert [f for f in ("F0", "F2-evo", "IMG") if f"{f} " not in said] == []


@pytest.mark.parametrize("field", ["kind", "e_source", "scope", "verdict"])
def test_the_form_check_knows_the_words_of_a_chain(field: str) -> None:
    """The check that names the place of an error: the bundled certificate has none, a word of no list is named with its path."""
    cert = json.loads((ROOT / "python" / "custodes_cert" / "selftest_certs" / "img_stack.json").read_text(encoding="utf-8"))
    assert api.locate(cert) == []
    listed = isinstance(cert["data"][field], list)
    cert["data"][field] = ["perhaps", *cert["data"][field][1:]] if listed else "perhaps"
    [found] = api.locate(cert)
    assert found["path"] == f"$.data.{field}" + "[0]" * listed and "is not one of" in found["message"], found


def test_a_certificate_of_the_new_kinds_opens_its_own_module() -> None:
    assert {k: v for k, v in emit.IMPORTS.items() if k.startswith("Q.img_")} == {
        "Q.img_stack": ("Custodes.Matrix.Transport", "Custodes.Imaging.Verdict"), "Q.img_grid": ("Custodes.Matrix.Transport", "Custodes.Imaging.Grid")}


# ------------------------------------------------------------------------------------------- the folders of the Z3 sweep

@pytest.fixture(name="z3_certs", scope="module")
def _z3_certs() -> Iterator[ModuleType]:
    """tools/independent/z3_certs.py, which imports z3 itself; none of its workers is started here."""
    name = "z3_certs_wiring_entries"
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "independent" / "z3_certs.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(name, None)


def folders_not_swept(dirs: Iterable[Path]) -> list[str]:
    """Folders of the table, and those of the corpus that hold a certificate, that the sweep does not read."""
    return sorted(({p.parent.name for p in CORPUS.glob("*/*.json")} | set(SWEPT)) - {d.name for d in dirs if d.parent == CORPUS})


def test_every_corpus_folder_with_certificates_is_swept(z3_certs: ModuleType) -> None:
    assert folders_not_swept(z3_certs.CERT_DIRS) == []


@pytest.mark.parametrize("folder", SWEPT)
def test_a_folder_that_is_not_swept_is_noticed(folder: str, z3_certs: ModuleType) -> None:
    assert list((CORPUS / folder).glob("*.json"))
    assert folders_not_swept([d for d in z3_certs.CERT_DIRS if d != CORPUS / folder]) == [folder]


def kinds_without_faults_in_the_sweep(kinds: Collection[str]) -> list[str]:
    return [k for k in FAULTS_SWEPT if k not in kinds]


def test_the_planted_faults_of_the_new_kinds_are_swept(z3_certs: ModuleType) -> None:
    """A kind that is missing there loses its faults without a word: the sweep counts fewer and still ends with 0."""
    kinds = z3_certs.EXTERNAL_FAULT_SPECS
    assert kinds_without_faults_in_the_sweep(kinds) == []
    for k in FAULTS_SWEPT:
        assert kinds_without_faults_in_the_sweep(without(kinds, k)) == [k]


def test_the_sweep_and_the_gate_name_the_same_families(z3_certs: ModuleType) -> None:
    of_kinds = set(z3_certs.FAMILY_OF.values()) | {"farkas"}      # farkas is read from two source files and has no kind of its own
    assert set(z3_certs.FAMILIES) == Z3_FAMILIES == of_kinds and len(z3_certs.FAMILIES) == len(Z3_FAMILIES)
    assert z3_certs.FAMILY_OF["Q.img_stack"] == z3_certs.FAMILY_OF["Q.img_grid"] == "imaging"


def test_the_words_of_a_chain_are_the_same_in_rust_and_python() -> None:
    rust = (ROOT / "rust" / "custodes-cert" / "src" / "spec.rs").read_text(encoding="utf-8")
    body = rust[rust.index("fn img_stack("):rust.index("fn img_grid(")]
    lists = [re.findall(r'"([a-z_]+)"', x) for x in (*re.findall(r'\("(?:kind|e_source)", \[(.*?)\]\)', body), *re.findall(r"img_word\(&data.*?&\[(.*?)\]\)", body))]
    assert lists == [list(x) for x in (specs_imaging.KINDS, specs_imaging.SOURCES, specs_imaging.SCOPES, specs_imaging.VERDICTS)]


# ------------------------------------------------------------------------------------------- the imports of the library

def imports(text: str) -> list[str]:
    return re.findall(r"^import (Custodes\.\S+)$", text, re.MULTILINE)


def library() -> dict[str, str]:
    """Every module file below lean/Custodes, read from the folder: its name and its text."""
    return {".".join(p.relative_to(LEAN).with_suffix("").parts): p.read_text(encoding="utf-8")
            for p in (LEAN / "Custodes").rglob("*.lean") if "_sabotage_tmp" not in p.name}


def modules_not_imported(root: str, files: dict[str, str]) -> list[str]:
    """Modules that `root` does not import itself. The parts of an imported module, which lie in the folder of its name and are
    reached from it (Topology.CP2.Deg0 from Topology.CP2), need no line of their own; any other module does, also when a second
    module imports it."""
    direct = imports(root)
    reached = set(direct)
    for top in direct:
        todo = [top]
        while todo:
            new = [m for m in imports(files.get(todo.pop(), "")) if m.startswith(f"{top}.") and m not in reached]
            reached.update(new)
            todo += new
    return sorted((set(files) | set(IMPORTED)) - reached)


def test_the_library_imports_every_module_of_its_folder() -> None:
    root, files = (LEAN / "Custodes.lean").read_text(encoding="utf-8"), library()
    lines = root.split()[1::2]
    assert root == "".join(f"import {m}\n" for m in lines), "a line of lean/Custodes.lean is no import"
    assert len(lines) == len(set(lines)) and set(imports(root)) <= set(files)
    assert modules_not_imported(root, files) == []


def test_a_module_without_its_import_is_noticed() -> None:
    root, files = (LEAN / "Custodes.lean").read_text(encoding="utf-8"), library()
    direct = imports(root)
    assert set(IMPORTED) <= set(direct)
    for m in direct:
        assert m in modules_not_imported(root.replace(f"import {m}\n", ""), files), m
    assert modules_not_imported(root, {**files, "Custodes.Games.Planted": ""}) == ["Custodes.Games.Planted"]
    assert modules_not_imported(root, {**files, "Custodes.Topology.CP2.Planted": ""}) == ["Custodes.Topology.CP2.Planted"]


# ------------------------------------------------------------------------------------------- the scopes of the steps

def scope_paths() -> dict[str, list[str]]:
    return {s.id: list((s.scope or {}).get("paths", [])) for s in runner.load_registry(ROOT).steps}


def not_in_scope(paths: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [(step, path) for step, path in SCOPE_ROWS if path not in paths.get(step, [])]


def test_the_steps_name_the_files_of_the_new_parts() -> None:
    assert not_in_scope(scope_paths()) == []


@pytest.mark.parametrize("step,path", SCOPE_ROWS)
def test_a_path_taken_out_of_a_scope_is_noticed(step: str, path: str) -> None:
    assert list(ROOT.glob(path)), f"{path} matches no file"
    paths = scope_paths()
    assert not_in_scope({**paths, step: without(paths[step], path)}) == [(step, path)]


# ------------------------------------------------------------------------------------------- the planted changes of the checkers

def changed_and_scoped(only: Iterable[str], paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """The modules that the step `mutmut` changes one line at a time, by its --only list, and those that its scope names."""
    scoped = [p.removeprefix("python/").removesuffix(".py").replace("/", ".") for p in paths]
    return sorted(g.removesuffix(".*") for g in only), sorted(scoped)


def test_every_module_in_the_scope_of_the_mutation_step_is_changed() -> None:
    command = next(s.command for s in runner.load_registry(ROOT).steps if s.id == "mutmut")
    only, paths = command[command.index("--only") + 1:], scope_paths()["mutmut"]
    changed, scoped = changed_and_scoped(only, paths)
    assert changed == scoped
    for g in only:
        changed, scoped = changed_and_scoped(without(only, g), paths)
        assert changed != scoped, g


def checkers_not_declared(table: dict[str, list[str]]) -> list[str]:
    return [f for f, modules in CHECKERS.items() if table.get(f) != modules]


def test_the_checkers_of_the_new_kinds_are_declared() -> None:
    table = toml_loads((ROOT / "tools" / "audit" / "checker_modules.toml").read_text(encoding="utf-8"))["family"]
    assert checkers_not_declared(table) == []
    for f, modules in CHECKERS.items():
        assert checkers_not_declared({k: v for k, v in table.items() if k != f}) == [f]
        assert all(checkers_not_declared({**table, f: without(modules, m)}) == [f] for m in modules)


# ------------------------------------------------------------------------------------------- the declarations of the library families

def declared_otherwise(entries: list[dict[str, Any]]) -> list[str]:
    """Families whose entry is not the one of the table, is missing, or is not in the table; and those that stand there twice."""
    found = [(f["id"], hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:16]) for f in entries]
    names = [name for name, _ in found]
    return sorted({name for name, _ in set(found) ^ set(DECLARED.items())} | {name for name in names if names.count(name) > 1})


def test_the_text_of_every_library_family_is_the_one_that_was_read() -> None:
    entries = toml_loads((ROOT / "gates" / "g8_family_scope.toml").read_text(encoding="utf-8"))["library_family"]
    assert declared_otherwise(entries) == []
    for k, f in enumerate(entries):
        others = entries[:k] + entries[k + 1:]
        assert declared_otherwise(others) == declared_otherwise([*entries, f]) == [f["id"]]
        for key, value in f.items():
            if key != "id":
                changed = {**f, key: value.replace(" ", "  ", 1) + "." if isinstance(value, str) else value[1:]}
                assert declared_otherwise([*others, changed]) == [f["id"]], (f["id"], key)


# ------------------------------------------------------------------------------------------- the texts that only a reader checks

def texts() -> dict[str, object]:
    def table(path: str) -> dict[str, Any]:
        return toml_loads((ROOT / path).read_text(encoding="utf-8"))
    steps, lean = table("steps.toml"), table("tests/ci_needs.toml")["file"]
    counts = json.loads((ROOT / "tests" / "baseline_counts.json").read_text(encoding="utf-8"))
    conditions = {c["spec_id"]: c for c in table("python/faults/conditions.toml")["spec"]}
    faults = table("tools/independent/fixtures/z3/faults.toml")["fault"]
    out: dict[str, object] = {f"family {f['id']}": f for f in table("gates/g8_family_scope.toml")["family"] if f["id"] == "imaging"}
    by = {s["id"]: s for s in steps["step"]}
    out["step z3"] = [by["z3"]["title"], by["z3"]["description"], by["z3"]["needs"], by["z3"]["scope"].get("families")]
    out["step imaging"] = {k: v for k, v in by["imaging"].items() if k != "scope"}      # its paths are asked for by its own test
    out["page of requirements"] = (ROOT / "docs" / "imaging" / "REQUIREMENTS.md").read_text(encoding="utf-8")      # approved by the owner as it stands
    rust = (ROOT / "tools" / "rust_spec_sabotage.py").read_text(encoding="utf-8")
    out["planted changes of the Rust re-check"] = re.findall(r'^    \("img_.*?\),$', rust, re.M | re.S)
    out["tool imaging"] = steps["tool"]["imaging"]
    names = ("legal_pairs", "imaging", "imaging_specs", "imaging_budget", "imaging_loops")
    out |= {f"baseline {n}": counts[f"_about_{n}"] for n in names}
    out |= {f"not in the paper {n}": table("docs/explainer/claims.toml")["not_in_total"][f"check_{n}"] for n in names}
    out |= {f"lean tests {f['path']}": f["why"] for f in lean if re.match("test_(imaging|legal)", f["path"])}
    out |= {f"conditions {k}": c for k, c in conditions.items() if k.startswith("Q.img_")}
    out["planted faults of the sweep"] = [f for f in faults if f["id"].startswith("z3_img_")]
    out["changes that are no faults"] = [list(e) for e in selftest.STILL_TRUE if e[0].startswith("img_")]
    return out


def read_otherwise(found: dict[str, object]) -> list[str]:
    now = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16] for k, v in found.items()}
    return sorted({k for k, _ in set(now.items()) ^ set(READ.items())})


def test_the_texts_are_the_ones_that_were_read() -> None:
    found = texts()
    assert read_otherwise(found) == []
    for k, v in found.items():
        assert read_otherwise({x: y for x, y in found.items() if x != k}) == read_otherwise({**found, k: [v]}) == [k]
