"""Read-time key compatibility (custodes_cert/keycompat.py): an old-scheme record is reused only when the ledger
verifies, the record is alive and intact, and every input of the new key is provably identical to the record's.

Throwaway keys and a throwaway ledger in a temporary folder; a fake Lean host (module table injected into
g3_replay's cache). Nothing here reads or writes ~/.cache/custodes."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import hashlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES  # noqa: E402
from gates.common import Report  # noqa: E402
from custodes_cert import decide, declledger as dl, keycompat as kc, passledger, sign  # noqa: E402
from tools import selftest_sample as ss  # noqa: E402
from tools import key_screen as ks  # noqa: E402

needs_ssh = pytest.mark.skipif(subprocess.run(["which", "ssh-keygen"], capture_output=True).returncode != 0,
                               reason="no ssh-keygen")
OLD_CODE = "a" * 64              # the code input as the old scheme spelled it (a bytes hash)
MODS = ["Lib", "Lib.A"]


def keygen(p: Path) -> str:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(p)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    return p.with_suffix(".pub").read_text(encoding="utf-8").strip()


def cited_rule(root: Path, key: Path | None, pair: tuple[str, str, str], kind: str = kc.RESULT_KIND,
               **says: object) -> kc.WrapperRule:
    """A wrapper rule for `pair` (old file bytes, old syntax trees, new syntax trees) and the regression result it
    cites, in the checkout `root`, signed with the throwaway `key` (None: unsigned). `says`: what the result says
    differently from a passing one for this pair."""
    test = "tests/test_g3_wrapper_regression.py"
    raw = json.dumps({"schema": kc.RESULT_SCHEMA, "test": test, "old_bytes": pair[0], "old_ast": pair[1],
                      "new_ast": pair[2], "passed": True, **says}, sort_keys=True).encode()
    sha = hashlib.sha256(raw).hexdigest()
    f = root / kc.RESULTS_REL / f"{sha}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(raw)
    if key is not None:
        sign.sign(f, key, kind)
    return kc.WrapperRule("c0ffee" * 6 + "abcd", *pair, test, sha, "test")


def ent(**kw: object) -> dl.Json:
    return dict(kw)


class World:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp / "k").mkdir()
        self.key = tmp / "k" / "battery-test"
        pub = keygen(self.key)
        self.root = tmp / "co"
        (self.root / "keys").mkdir(parents=True)
        (self.root / "keys" / "allowed_signers").write_text(
            f'dc@test namespaces="custodes.declcert/1,custodes.passledger/1" {pub}\n', encoding="utf-8")
        self.alex = tmp / "alex"
        self.store = self.alex / "ledger"
        monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(self.alex))
        monkeypatch.setenv(dl.PIN_ENV, str(tmp / "pin" / "ledger.pin"))
        monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(tmp / "passledger"))
        monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(self.key))
        host, files, srcs = ks._fake_host(tmp)
        self.host = host
        monkeypatch.setitem(g3._MODULES, str(host), (files, srcs))
        monkeypatch.setitem(g3._OLEANS, str(host), ks.write_oleans(host, ks.BUILT))
        self.nodes = [hashlib.sha256(f"node {i}".encode()).hexdigest() for i in range(3)]

    def append(self, entries: list[dl.Json]) -> None:
        dl.append(self.store, self.root, self.root, entries, self.key)

    def open(self) -> dl.Ledger:
        return dl.open_ledger(self.store, self.root, dl.checkpoints(self.store, self.root))

    def old_record(self, doc: dict[str, object], pathb: dict[str, dict[str, object]]) -> str:
        """Certify the nodes, write an old-scheme unit record (record file, cached export) and path B lines."""
        p = self.alex / "decls" / "b1.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("certificate file\n", encoding="utf-8")
        ents: list[dl.Json] = [ent(op="batch", file="decls/b1.jsonl", cert=dl.sha256_file(p))]
        ents += [ent(op="cert", key=k, b="last") for k in self.nodes]
        old = kc.key_of(doc, OLD_CODE)
        cdir = self.store / "exports" / old
        cdir.mkdir(parents=True)
        files: dict[str, str] = {}
        for nm in dl.CACHED:
            (cdir / nm).write_text(f"{nm} content\n", encoding="utf-8")
            files[nm] = dl.sha256_file(cdir / nm)
        rec = {"schema": dl.UNIT_SCHEMA, "unit": "library", "key": old, "node_keys": self.nodes, "decls": 3,
               "files": files}
        raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
        (self.store / "units").mkdir(parents=True, exist_ok=True)
        (self.store / "units" / f"{old}.json").write_bytes(raw)
        ents.append(ent(op="unit", key=old, file=f"units/{old}.json", cert=hashlib.sha256(raw).hexdigest()))
        ents += [ent(op="pathb", key=kc.key_of(d, OLD_CODE), module=m) for m, d in pathb.items()]
        self.append(ents)
        return old


def compat(w: World, lg: dl.Ledger, same_code: bool = True) -> kc.G3Compat:
    v = kc.CodeVersion("c0ffee" * 6 + "abcd", OLD_CODE, g3._code_hash() if same_code else "f" * 64,
                       () if same_code else ("g3_replay.py:replay",))
    return kc.G3Compat(g3, lg, w.store, g3._code_hash(), [v])


def setup(tmp: Path, monkeypatch: pytest.MonkeyPatch, same_code: bool = True) -> tuple[World, kc.G3Compat, str]:
    w = World(tmp, monkeypatch)
    probe = kc.G3Compat(g3, dl.Ledger(w.store), w.store, g3._code_hash(), [])
    old = w.old_record(probe.unit_doc(w.host, MODS, {}), probe.pathb_docs(w.host, MODS, {}))
    return w, compat(w, w.open(), same_code), old


def snapshot(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*"))
            if p.is_file()}


def assert_accepts_valid(c: kc.G3Compat, w: World) -> None:
    new = g3.unit_key("library", w.host, MODS, {})
    o = kc.classify_unit(c, "library", new, c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.COMPAT and o.hit is not None, o.reason


def assert_refuses_changed_code(c: kc.G3Compat, w: World) -> None:
    new = g3.unit_key("library", w.host, MODS, {})
    o = kc.classify_unit(c, "library", new, c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and "checking code differs" in o.reason, o.reason


# ----------------------------------------------------------------------------------------------- tests

def test_key_documents_match_g3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """keycompat builds the same key documents as g3_replay.unit_key and pathb_keys (only the code input differs
    between schemes); a divergence here would make compat lookups miss, never accept wrongly."""
    host, files, srcs = ks._fake_host(tmp_path)
    monkeypatch.setitem(g3._MODULES, str(host), (files, srcs))
    monkeypatch.setitem(g3._OLEANS, str(host), ks.write_oleans(host, ks.BUILT))
    c = kc.G3Compat(g3, dl.Ledger(tmp_path), tmp_path, g3._code_hash(), [])
    for mods, s in ((MODS, {}), (["G3Cert0"], {"G3Cert0": "import Lib\n"}), (["Top"], {})):
        assert kc.key_of(c.unit_doc(host, mods, s), g3._code_hash()) == g3.unit_key("x", host, mods, s)
        docs = c.pathb_docs(host, mods, s)
        for m, k in g3.pathb_keys(host, mods, s).items():
            assert kc.key_of(docs[m], g3._code_hash()) == k == kc.keyer(docs[m])(g3._code_hash())


def test_current_code_input_matches_g3() -> None:
    paths = kc.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE)
    cur = [(p.name, p.read_bytes()) for p in paths]
    assert kc.ast_code_hash(cur, g3.code_digest, g3.KEY_EXEMPT) == g3._code_hash()


@needs_ssh
def test_valid_record_is_reused_and_release_lookup_hits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, c, old = setup(tmp_path, monkeypatch)
    assert_accepts_valid(c, w)
    # through the hook, as gate() installs it: the release lookup then counts the unit and its path B modules
    for name in ("open_ledger_run", "unit_key", "pathb_keys", "cached_unit", "finish_ledger"):
        monkeypatch.setattr(g3, name, getattr(g3, name))
    monkeypatch.setattr(g3, "_keycompat_installed", False, raising=False)
    lrun = SimpleNamespace(lg=c.lg, store=w.store, release=True)
    def fake_open(rep: object, root: Path) -> object:
        return lrun

    def fake_build(g: object, lg: object, st: object) -> kc.G3Compat:
        return c

    monkeypatch.setattr(g3, "open_ledger_run", fake_open)
    monkeypatch.setattr(kc.G3Compat, "build", staticmethod(fake_build))
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    before = snapshot(w.store)
    kc.install_g3(g3)
    rep = Report("G3")
    assert cast(object, g3.open_ledger_run(rep, w.root)) is lrun
    new = g3.unit_key("library", w.host, MODS, {})
    assert new != old and new in c.lg.units
    look = g3.cached_unit(cast(g3.LedgerRun, lrun), new, "library", rep)
    assert look is not None and look.whole and look.record is not None and look.record["key"] == old
    assert any("reused (compat: old-scheme record" in n for n in rep.notes)
    bkeys = g3.pathb_keys(w.host, MODS, {})
    assert decide.ask("pathb", [dl.module_line(c.lg, k, m) for m, k in bkeys.items()], True,
                      g3.release_cold()).words["M"] == ["reused"] * len(MODS)
    assert snapshot(w.store) == before                    # nothing written: no line, no record, no export
    assert w.open().head == dl.open_ledger(w.store, w.root, dl.checkpoints(w.store, w.root)).head


def install(w: World, c: kc.G3Compat, monkeypatch: pytest.MonkeyPatch, release: bool) -> g3.LedgerRun:
    """The hook as gate() installs it, over a fixed ledger run (nothing opened, nothing written)."""
    for name in ("open_ledger_run", "unit_key", "pathb_keys", "cached_unit", "finish_ledger"):
        monkeypatch.setattr(g3, name, getattr(g3, name))
    monkeypatch.setattr(g3, "_keycompat_installed", False, raising=False)
    lrun = g3.LedgerRun(lg=c.lg, store=w.store, keys_root=w.root, pending=[], lock=threading.Lock(),
                        fresh_keys=set(), release=release)

    def fake_open(rep: object, root: Path) -> object:
        return lrun

    def fake_build(g: object, lg: object, st: object) -> kc.G3Compat:
        return c

    monkeypatch.setattr(g3, "open_ledger_run", fake_open)
    monkeypatch.setattr(kc.G3Compat, "build", staticmethod(fake_build))
    kc.install_g3(g3)
    return lrun


def admits(lrun: g3.LedgerRun, w: World, rep: Report) -> bool:
    """Whether the run reuses the unit record and every path B module (cached_unit hit, keys alive)."""
    g3.open_ledger_run(rep, w.root)
    ukey = g3.unit_key("library", w.host, MODS, {})
    look = g3.cached_unit(lrun, ukey, "library", rep)
    lg = lrun.lg
    bkeys = g3.pathb_keys(w.host, MODS, {})
    return look is not None and look.whole and all(dl.pathb_counts(lg, k, m) for m, k in bkeys.items())


@needs_ssh
def test_wrapper_rule_admits_only_its_code_pair_and_never_in_a_cold_release(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """A record whose code differs from today's only by an admitted wrapper pair is reused in a non-release run and
    in a warm release (A30 as amended 19 December 2026), labeled "reused (compat ...)" with the rule, never PASS. A
    pair not admitted, an altered record, or a cold release (CUSTODES_G3_RELEASE_COLD=1, --release --cold) admits
    nothing. Nothing is written. The rule cites a result signed with a throwaway key; without its signature it admits
    nothing (every way a result is refused: tests/test_hotfix_acceptance.py)."""
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    w, c, old = setup(tmp_path, monkeypatch, same_code=False)
    # a checkout with the same code and a signer of its own
    for rel in (*(f"python/custodes_cert/{n}" for n in ("declcert.py", "declledger.py", "decide.py")),
                *(f"lean/{n}" for n in decide.KEYED)):
        (w.root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CUSTODES / rel, w.root / rel)
    monkeypatch.setattr(g3, "CUSTODES", w.root)
    keygen(tmp_path / "k" / "results")
    with open(w.root / "keys" / "allowed_signers", "a", encoding="utf-8") as fh:
        fh.write('results@test namespaces="custodes.wrapperresult/1" '
                 + (tmp_path / "k" / "results.pub").read_text(encoding="utf-8"))
    rule = cited_rule(w.root, tmp_path / "k" / "results", (OLD_CODE, "f" * 64, g3._code_hash()))
    before = snapshot(w.store)
    assert not admits(install(w, c, monkeypatch, False), w, Report("G3"))              # no rule for the pair
    monkeypatch.setattr(kc, "WRAPPER_RULES", (rule,))
    rep = Report("G3")
    assert admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, False), w, rep)
    notes = " | ".join(rep.notes)
    assert f"reused (compat: old-scheme record {old[:16]}" in notes and kc.RULE_G3_WRAPPER in notes
    assert "REUSED, not PASS" in notes
    assert admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, True), w, Report("G3"))  # warm
    monkeypatch.setenv(g3.RELEASE_COLD_ENV, "1")
    assert not admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, True), w, Report("G3"))
    monkeypatch.delenv(g3.RELEASE_COLD_ENV)
    monkeypatch.setattr(kc, "WRAPPER_RULES", (kc.WrapperRule(rule.commit, rule.old_bytes, rule.old_ast, "9" * 64,
                                                              rule.test, rule.result_sha256, rule.note),))
    assert not admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, False), w, Report("G3"))
    monkeypatch.setattr(kc, "WRAPPER_RULES", (rule,))
    f = w.store / "units" / f"{old}.json"
    raw = f.read_bytes()
    f.write_bytes(raw.replace(b'"decls":3', b'"decls":4'))
    assert not admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, False), w, Report("G3"))
    f.write_bytes(raw)
    sign.sig_path(w.root / kc.RESULTS_REL / f"{rule.result_sha256}.json").unlink()
    assert not admits(install(w, compat(w, w.open(), same_code=False), monkeypatch, False), w, Report("G3"))
    assert snapshot(w.store) == before


@needs_ssh
def test_record_whose_checking_code_changed_is_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, c, _ = setup(tmp_path, monkeypatch, same_code=False)
    assert_refuses_changed_code(c, w)
    assert dl.look_at_unit(c.lg, w.store, g3.unit_key("library", w.host, MODS, {})) is None


@needs_ssh
def test_sabotage_identity_check_off_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: treat every committed code version as eligible (rule b off). The changed-code guard must fail."""
    w, c, _ = setup(tmp_path, monkeypatch, same_code=False)
    monkeypatch.setattr(kc.G3Compat, "eligible", property(lambda self: list(self.versions)))
    with pytest.raises(AssertionError):
        assert_refuses_changed_code(c, w)


@needs_ssh
def test_altered_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, c, old = setup(tmp_path, monkeypatch)
    f = w.store / "units" / f"{old}.json"
    f.write_bytes(f.read_bytes().replace(b'"decls":3', b'"decls":4'))
    new = g3.unit_key("library", w.host, MODS, {})
    o = kc.classify_unit(c, "library", new, c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and dl.R_CERT in o.reason


@needs_ssh
def test_forged_ledger_head_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, _, _ = setup(tmp_path, monkeypatch)
    other = tmp_path / "k" / "intruder"
    keygen(other)
    from custodes_cert import sign
    sign.sign(w.store / dl.HEAD, other, dl.KIND)          # a head signed by a key outside allowed_signers
    with pytest.raises(dl.LedgerError, match=dl.R_SIG):
        w.open()                                          # nothing of this ledger ever reaches compat


@needs_ssh
def test_revoked_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, _, old = setup(tmp_path, monkeypatch)
    w.append([{"op": "revoke", "key": old, "reason": "test"}])
    c = compat(w, w.open())
    o = kc.classify_unit(c, "library", g3.unit_key("library", w.host, MODS, {}), c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and "revoked" in o.reason


@needs_ssh
def test_revoked_path_b_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the module whose old-scheme path B record is revoked is replayed again."""
    w, c, _ = setup(tmp_path, monkeypatch)
    docs = c.pathb_docs(w.host, MODS, {})
    keys = g3.pathb_keys(w.host, MODS, {})
    assert {kc.classify_pathb(c, m, keys[m], docs[m], m).status for m in MODS} == {kc.COMPAT}
    w.append([{"op": "revoke", "key": kc.key_of(docs["Lib.A"], OLD_CODE), "reason": "test"}])
    c = compat(w, w.open())
    said = {m: kc.classify_pathb(c, m, keys[m], docs[m], m) for m in MODS}
    assert said["Lib"].status == kc.COMPAT
    assert said["Lib.A"].status == kc.RECOMPUTE and said["Lib.A"].hit is None and "revoked" in said["Lib.A"].reason


@needs_ssh
def test_revoked_node_key_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w, _, _ = setup(tmp_path, monkeypatch)
    w.append([{"op": "revoke", "key": w.nodes[1], "reason": "test"}])
    c = compat(w, w.open())
    o = kc.classify_unit(c, "library", g3.unit_key("library", w.host, MODS, {}), c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and "node key" in o.reason


@needs_ssh
def test_record_lacking_an_input_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record whose inputs cannot be shown identical to today's (here: a module's .olean content changed since,
    so no old key is a preimage of today's inputs) is not reused; nor is one whose cached export is gone."""
    w, c, old = setup(tmp_path, monkeypatch)
    files, srcs = g3._MODULES[str(w.host)]
    g3._MODULES[str(w.host)] = ({**files, "Dep": [(".olean", "9" * 64)]}, srcs)
    o = kc.classify_unit(c, "library", g3.unit_key("library", w.host, MODS, {}), c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and "no old-scheme record has today's inputs" in o.reason
    g3._MODULES[str(w.host)] = (files, srcs)
    (w.store / "exports" / old / "x.digest").unlink()
    o = kc.classify_unit(c, "library", g3.unit_key("library", w.host, MODS, {}), c.unit_doc(w.host, MODS, {}))
    assert o.status == kc.RECOMPUTE and "cached export" in o.reason


@needs_ssh
def test_forecast_and_classification_leave_the_ledger_byte_identical(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    w, _, _ = setup(tmp_path, monkeypatch)
    before = snapshot(w.alex)
    for same in (True, False):
        cc = compat(w, w.open(), same)
        kc.classify_unit(cc, "library", g3.unit_key("library", w.host, MODS, {}), cc.unit_doc(w.host, MODS, {}))
        docs = cc.pathb_docs(w.host, MODS, {})
        for m, k in g3.pathb_keys(w.host, MODS, {}).items():
            kc.classify_pathb(cc, m, k, docs[m], m)
    assert snapshot(w.alex) == before


# ----------------------------------------------------------------------------------- self-test records

def st_inputs(extra: dict[str, str]) -> list[tuple[str, str]]:
    base = {"file:tools/selftest_advanced.py": "1" * 64, "config:key_scheme": "2" * 64}
    return sorted({**base, **extra}.items())


@needs_ssh
def test_selftest_compat_accepts_identical_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    old = st_inputs({"tree:gates": "3" * 64})                 # the old key had one more input
    p, why = ss.record_full_run(w.root, old, "PASS", {"run": "r"})
    assert p is not None, why
    ok, why = ss.full_run_recorded(w.root, st_inputs({}))
    assert ok and "reused (compat: old-scheme record" in why


@needs_ssh
def test_selftest_compat_refuses_a_differing_or_missing_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    ss.record_full_run(w.root, st_inputs({}), "PASS", {"run": "r"})
    ok, why = ss.full_run_recorded(w.root, st_inputs({"config:fault_items": "4" * 64}))   # absent from the record
    assert not ok and "absent: config:fault_items" in why
    bad = [(n, "5" * 64 if n == "file:tools/selftest_advanced.py" else d) for n, d in st_inputs({})]
    ok, why = ss.full_run_recorded(w.root, bad)
    assert not ok and "differ: file:tools/selftest_advanced.py" in why


@needs_ssh
def test_selftest_compat_refuses_an_unsigned_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    p, _ = ss.record_full_run(w.root, st_inputs({"tree:gates": "3" * 64}), "PASS", {"run": "r"})
    assert p is not None
    p.with_name(p.name + ".sig").unlink()
    ok, why = ss.full_run_recorded(w.root, st_inputs({}))
    assert not ok and "signature missing" in why
    assert passledger.ledger_dir(w.root).is_dir()
