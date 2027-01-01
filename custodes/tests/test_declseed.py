"""Seeding the shared ledger from signed declaration bundles (declseed.py), and content-only keys (P1 items 2, 3 and
6 of ITERATION_TIME_PLAN.md). Every property is also tested under sabotage: the check removed in a copy of its
function must let the planted fault through.

- A good signed bundle seeds exactly the keys G3 computes for the same content under today's policy.
- A bad signature, and a toolchain or pin mismatch, are refused and nothing is imported.
- A node that reaches an axiom outside {propext, Classical.choice, Quot.sound} is not seeded, nor its dependents.
- One declaration exported by two projects gets one key and one ledger entry.
- An edit changes only the edited declaration's key and its dependents' keys.

Throwaway keys only."""
from __future__ import annotations

import inspect
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import FunctionType, ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates.common import ALLOWED_AXIOMS  # noqa: E402
from custodes_cert import declcert, declledger as dl, declseed, sign  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TC = "leanprover/lean4:v4.35.0"
PINS = {p: str(i) * 64 for i, p in enumerate(declcert.PIN_NAMES, 1)}
POL = "today-policy"
PERMITTED = frozenset(ALLOWED_AXIOMS)
Name = declcert.Name
F = declcert.Facts


def mutate(monkeypatch: pytest.MonkeyPatch, mod: ModuleType, fn: str, old: str, new: str) -> None:
    src = textwrap.dedent(inspect.getsource(getattr(mod, fn)))
    assert src.count(old) == 1, (fn, old)
    ns: dict[str, object] = {}
    exec(compile(src.replace(old, new), f"<sabotaged {fn}>", "exec"), mod.__dict__, ns)
    f = ns[fn]
    assert isinstance(f, FunctionType)
    monkeypatch.setattr(mod, fn, f)


def closure(extra_axiom: bool = False) -> dict[Name, declcert.Facts]:
    c: dict[Name, declcert.Facts] = {
        ("propext",): F("axiom", "tp", "-", frozenset({("propext",)}), frozenset()),
        ("f",): F("def", "tf", "vf", frozenset({("f",)}), frozenset()),
        ("g",): F("thm", "tg", "vg", frozenset({("g",)}), frozenset({("f",), ("propext",)})),
    }
    if extra_axiom:
        c[("evil",)] = F("axiom", "te", "-", frozenset({("evil",)}), frozenset())
        c[("bad",)] = F("thm", "tb", "vb", frozenset({("bad",)}), frozenset({("evil",), ("g",)}))
        c[("worse",)] = F("thm", "tw", "vw", frozenset({("worse",)}), frozenset({("bad",)}))
    return c


class World:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        kd = tmp / "k"
        kd.mkdir()
        self.key, self.other = kd / "good", kd / "other"
        for k in (self.key, self.other):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", k.name, "-f", str(k)], check=True,
                           capture_output=True, stdin=subprocess.DEVNULL)
        self.root = tmp / "root"
        (self.root / "keys").mkdir(parents=True)
        pub = self.key.with_suffix(".pub").read_text(encoding="utf-8").strip()
        (self.root / "keys" / "allowed_signers").write_text(
            f'seed@test namespaces="custodes.declcert/1" {pub}\n', encoding="utf-8")
        self.alex = tmp / "alex"
        monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(self.alex))
        monkeypatch.setenv(dl.PIN_ENV, str(tmp / "pin" / "p.pin"))
        self.n = 0

    def bundle(self, facts: Mapping[Name, declcert.Facts], pins: Mapping[str, str] = PINS,
               signer: str = "good") -> Path:
        """A pre-ledger bundle (no policy field), as G3 wrote them before this branch, signed."""
        self.n += 1
        keys = declcert.compute_keys(facts, TC, pins)
        header = {"closure_sha256": f"{self.n:064x}", "toolchain": TC, "pins": dict(pins), "leanchecker": "PASS",
                  "nanoda": "PASS", "run": f"run{self.n}"}
        p = declcert.write_bundle(self.alex / "decls", self.root.parent / "elsewhere", header, facts, keys)
        sign.sign(p, self.key if signer == "good" else self.other, declcert.KIND)
        return p

    def seed(self, bundles: Iterable[Path]) -> declseed.SeedResult:
        return declseed.seed(list(bundles), self.alex, self.root.parent / "elsewhere", self.root, self.key, TC, PINS,
                             POL, PERMITTED)

    def ledger(self) -> dl.Ledger:
        st = self.alex / "ledger"
        return dl.open_ledger(st, self.root, dl.checkpoints(st, self.root.parent / "elsewhere"))


def today(facts: Mapping[Name, declcert.Facts]) -> dict[Name, str]:
    return declcert.compute_keys(facts, TC, PINS, POL)


# ------------------------------------------------------------------------------------------------ seeding

def test_good_bundle_seeds_todays_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    r = w.seed([w.bundle(closure())])
    assert not r.refused and r.new_keys == 3
    lg = w.ledger()
    assert all(lg.alive(k) for k in today(closure()).values())
    assert dl.plan(lg, {k: set() for k in today(closure()).values()}).findings == []


def refusal_bad_signature(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> declseed.SeedResult:
    w = World(tmp, monkeypatch)
    return w.seed([w.bundle(closure(), signer="other")])


def refusal_pin_mismatch(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> declseed.SeedResult:
    w = World(tmp, monkeypatch)
    return w.seed([w.bundle(closure(), pins={**PINS, "nanoda_bin": "f" * 64})])


def test_bad_signature_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = refusal_bad_signature(tmp_path, monkeypatch)
    assert r.new_keys == 0 and r.refused and r.refused[0][1].startswith("bad signature")


def test_hash_mismatch_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = refusal_pin_mismatch(tmp_path, monkeypatch)
    assert r.new_keys == 0 and r.refused and r.refused[0][1].startswith("hash mismatch: nanoda_bin")


def test_extra_axiom_does_not_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    r = w.seed([w.bundle(closure(extra_axiom=True))])
    k = today(closure(extra_axiom=True))
    lg = w.ledger()
    assert not lg.alive(k[("evil",)]) and not lg.alive(k[("bad",)]) and not lg.alive(k[("worse",)])
    assert all(lg.alive(k[n]) for n in (("f",), ("g",), ("propext",)))
    assert (r.axiom_ok, r.axiom_refused) == (3, 3)


def test_sabotage_signature_check_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declseed, "check", "if not v.ok:", "if False:")
    assert refusal_bad_signature(tmp_path, monkeypatch).new_keys > 0


def test_sabotage_pin_check_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declseed, "check", "bad = [p for p in declcert.PIN_NAMES if hp.get(p) != pins.get(p)]",
           "bad: list[str] = []")
    assert refusal_pin_mismatch(tmp_path, monkeypatch).new_keys > 0


def test_sabotage_axiom_check_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declseed, "seed", "bad = {k for k, ax in reach.items() if not ax <= permitted}",
           "bad: set[str] = set()")
    w = World(tmp_path, monkeypatch)
    w.seed([w.bundle(closure(extra_axiom=True))])
    assert w.ledger().alive(today(closure(extra_axiom=True))[("bad",)])


def seed_with_row_deleted(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[declseed.SeedResult, World]:
    """A validly signed bundle from which the row of f (a dependency of g) was deleted."""
    import json
    w = World(tmp, monkeypatch)
    p = w.bundle(closure())
    lines = p.read_bytes().splitlines()
    head = json.loads(lines[0])
    kept = [ln for ln in lines[1:] if json.loads(ln)["name"] != ["f"]]
    head["decl_count"] = len(kept)
    p.write_bytes(b"\n".join([declcert.canonical(head), *kept]) + b"\n")
    sign.sign(p, w.key, declcert.KIND)
    return w.seed([p]), w


def test_missing_dependency_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r, w = seed_with_row_deleted(tmp_path, monkeypatch)
    assert r.refused and "not in the bundle" in r.refused[0][1]
    assert not w.ledger().alive(today(closure())[("g",)])


def test_missing_dependency_fails_closed_in_translate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declcert, "check_bundle", "if missing:", "if False:")
    r, w = seed_with_row_deleted(tmp_path, monkeypatch)
    assert not r.refused and r.axiom_refused >= 2          # f's placeholder and g
    assert not any(w.ledger().alive(k) for k in w.ledger().certs if k != today(closure())[("propext",)])


def test_sabotage_missing_dependency_as_no_axioms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declcert, "check_bundle", "if missing:", "if False:")
    mutate(monkeypatch, declseed, "translate", 'axioms[k] = frozenset({f"<missing dependency {k[:12]}>"})',
           "axioms[k] = frozenset()")
    r, _ = seed_with_row_deleted(tmp_path, monkeypatch)
    assert r.new_keys == 2                                 # g (depending on a missing row) was seeded


# ------------------------------------------------------------------------------------- audit (P7.1, hash only)

def tampered_store(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[str, str]], str]:
    """A seeded store, plus a validly signed append of a cert entry whose key its batch file does not produce."""
    w = World(tmp, monkeypatch)
    w.seed([w.bundle(closure())])
    assert declseed.audit(w.ledger(), POL) == []
    b = next(iter(w.ledger().batches))
    forged = "e" * 64
    seq = w.ledger().head.count
    dl.append(w.alex / "ledger", w.root.parent / "elsewhere", w.root,
              [{"op": "cert", "key": forged, "b": b}], w.key)
    assert seq < w.ledger().head.count
    return declseed.audit(w.ledger(), POL), forged


def test_audit_catches_a_tampered_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad, forged = tampered_store(tmp_path, monkeypatch)
    assert [k for k, _ in bad] == [forged]


def test_sabotage_audit_membership_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declseed, "audit_batch", "for k in keys if k not in computed]", "for k in keys if False]")
    assert tampered_store(tmp_path, monkeypatch)[0] == []


# ------------------------------------------------------------------------------------------ content-only keys

def two_projects() -> tuple[dict[Name, declcert.Facts], dict[Name, declcert.Facts]]:
    a = {**closure(), ("onlyA",): F("thm", "ta", "va", frozenset({("onlyA",)}), frozenset({("g",)}))}
    b = {("unrelatedB",): F("def", "tu", "vu", frozenset({("unrelatedB",)}), frozenset()), **closure()}
    return a, b


def test_one_declaration_two_projects_one_key_one_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = two_projects()
    assert today(a)[("g",)] == today(b)[("g",)]
    w = World(tmp_path, monkeypatch)
    w.seed([w.bundle(a), w.bundle(b)])
    lines = (w.alex / "ledger" / dl.LEDGER).read_text(encoding="utf-8")
    assert lines.count(today(a)[("g",)]) == 1


def test_sabotage_project_in_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = declcert.node_key
    project = ["A"]

    def node_key(members: Iterable[tuple[Name, str, str, str]], toolchain: str, pins: Mapping[str, str],
                 dep_keys: Iterable[str], policy: str | None = None) -> str:
        return orig(members, toolchain + project[0], pins, dep_keys, policy)

    monkeypatch.setattr(declcert, "node_key", node_key)
    a, b = two_projects()
    ka = today(a)
    project[0] = "B"
    assert ka[("g",)] != today(b)[("g",)]          # the property test above would fail


def edit_effect() -> tuple[set[Name], set[Name]]:
    base = closure()
    k0 = today(base)
    leaf = {**base, ("g",): F("thm", "tg", "vg-edited", frozenset({("g",)}), frozenset({("f",), ("propext",)}))}
    dep = {**base, ("f",): F("def", "tf", "vf-edited", frozenset({("f",)}), frozenset())}
    return ({n for n, k in today(leaf).items() if k != k0[n]}, {n for n, k in today(dep).items() if k != k0[n]})


def test_edit_changes_only_its_own_and_dependents_keys() -> None:
    leaf, dep = edit_effect()
    assert leaf == {("g",)}
    assert dep == {("f",), ("g",)}


# ------------------------------------------------------------------ unit and path B keys: content, not location

def fake_project(base: Path, own_b: bytes = b"B1") -> Path:
    """A project with own modules Own.A (imports Own.B and M.X) and Own.B, and a package module M.X, at `base`."""
    from tools.key_screen import fake_olean
    host = base / "proj"
    lib = host / ".lake" / "build" / "lib" / "lean"
    pkg = base / "pkgs" / "mathlib"
    plib = pkg / ".lake" / "build" / "lib" / "lean"
    for d, m, src, ol in ((host, "Own/A", "import Own.B\nimport M.X\n", b"A1"), (host, "Own/B", "", own_b),
                          (pkg, "M/X", "", b"X1")):
        (d / f"{m}.lean").parent.mkdir(parents=True, exist_ok=True)
        (d / f"{m}.lean").write_text(src, encoding="utf-8")
        o = (lib if d == host else plib) / f"{m}.olean"
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(fake_olean(["Own.B", "M.X"] if m == "Own/A" else [], ol.decode()))
    (host / "Other.lean").write_text("", encoding="utf-8")
    o = lib / "Other.olean"
    o.write_bytes(b"O1")
    return host


def keys_of(host: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, dict[str, str]]:
    from gates import g3_replay as g3
    lp = f"{host / '.lake/build/lib/lean'}:{host.parent / 'pkgs/mathlib/.lake/build/lib/lean'}"
    def lean_path(h: Path, e: Path | None) -> str:
        return lp

    def policy_of(h: Path) -> str:
        return POL

    monkeypatch.setattr(g3, "lean_path", lean_path)
    monkeypatch.setattr(g3, "_code_hash", lambda: "code")
    monkeypatch.setattr(g3, "policy_of", policy_of)
    monkeypatch.setattr(g3, "_OLEAN_SETS", {})
    monkeypatch.setattr(g3, "_MODULES", {})
    mods = ["Own.A", "Own.B"]
    return g3.unit_key("label", host, ["Own.A"], {}), g3.pathb_keys(host, mods, {})


def test_unit_keys_are_content_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    u1, b1 = keys_of(fake_project(tmp_path / "one"), monkeypatch)
    u2, b2 = keys_of(fake_project(tmp_path / "two"), monkeypatch)
    assert (u1, b1) == (u2, b2)                     # same content in two projects: same keys
    h = fake_project(tmp_path / "three")
    (h / ".lake/build/lib/lean/Other.olean").write_bytes(b"O2")
    assert keys_of(h, monkeypatch) == (u1, b1)      # a module outside the import closure changed: no key changes
    u4, b4 = keys_of(fake_project(tmp_path / "four", own_b=b"B2"), monkeypatch)
    assert u4 != u1 and b4["Own.B"] != b1["Own.B"] and b4["Own.A"] != b1["Own.A"]


def test_sabotage_unit_key_binds_every_olean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gates import g3_replay as g3
    mutate(monkeypatch, g3, "_content_of", "clo = import_closure(host, roots)", "clo = None")
    h = fake_project(tmp_path / "three")
    u1, _ = keys_of(h, monkeypatch)
    (h / ".lake/build/lib/lean/Other.olean").write_bytes(b"O2")
    assert keys_of(h, monkeypatch)[0] != u1         # the test above would fail


def test_sabotage_project_path_in_unit_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gates import g3_replay as g3
    mutate(monkeypatch, g3, "unit_key", '"modules": sorted(mods),', '"modules": sorted(mods), "host": str(host),')
    assert keys_of(fake_project(tmp_path / "one"), monkeypatch)[0] != keys_of(
        fake_project(tmp_path / "two"), monkeypatch)[0]


def test_sabotage_dependency_keys_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declcert, "node_key", '"deps": sorted(set(dep_keys))', '"deps": []')
    assert edit_effect()[1] == {("f",)}            # the dependent g no longer re-keys: the test above fails
