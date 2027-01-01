"""Declaration certificates (custodes.declcert/1, v0.1.8 decision 6 as amended): keys chain through direct
dependencies, blocks and cycles share one node, bundles are written outside the checkout and recompute, the
index ignores unsigned, forged, foreign-key, inconsistent and other-run bundles, and G3 writes a bundle per
passing unit and checks the imported cone in a release run.

The end-to-end tests run G3 in process on a copy of gates/fixtures/g3/pass_decide (Lean core only), with a
throwaway signing key made in pytest's temporary folder."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ELAN_BIN, Report  # noqa: E402
from custodes_cert import declcert, sign  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402

needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)")
needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TC = "leanprover/lean4:v4.35.0"
PINS = {"lean": "1" * 64, "leanchecker": "2" * 64, "nanoda_bin": "3" * 64}
F = declcert.Facts


def closure() -> dict[declcert.Name, declcert.Facts]:
    blk = frozenset({("T",), ("T", "mk"), ("T", "rec")})
    return {
        ("T",): F("inductive", "a1", "-", blk, frozenset()),
        ("T", "mk"): F("ctor", "a2", "-", blk, frozenset()),
        ("T", "rec"): F("rec", "a3", "b3", blk, frozenset()),
        ("f",): F("def", "a4", "b4", frozenset({("f",)}), frozenset({("T",)})),
        ("g",): F("thm", "a5", "b5", frozenset({("g",)}), frozenset({("f",)})),
        ("h",): F("thm", "a6", "b6", frozenset({("h",)}), frozenset({("T", "mk")})),
    }


def test_block_members_share_one_key_and_keys_chain() -> None:
    k = declcert.compute_keys(closure(), TC, PINS)
    assert k[("T",)] == k[("T", "mk")] == k[("T", "rec")]
    assert len({k[("T",)], k[("f",)], k[("g",)], k[("h",)]}) == 4
    c = closure()
    c[("T", "rec")] = replace(c[("T", "rec")], type_hash="changed")
    k2 = declcert.compute_keys(c, TC, PINS)
    assert all(k2[n] != k[n] for n in k)          # every key above the block changes, g two levels up
    c = closure()
    c[("g",)] = replace(c[("g",)], value_hash="other")
    k3 = declcert.compute_keys(c, TC, PINS)
    assert k3[("g",)] != k[("g",)] and all(k3[n] == k[n] for n in k if n != ("g",))


def test_key_covers_toolchain_and_pins() -> None:
    k = declcert.compute_keys(closure(), TC, PINS)
    assert declcert.compute_keys(closure(), TC + "x", PINS)[("T",)] != k[("T",)]
    assert declcert.compute_keys(closure(), TC, {**PINS, "nanoda_bin": "4" * 64})[("T",)] != k[("T",)]
    with pytest.raises(declcert.DeclCertError, match="no pin for leanchecker"):
        declcert.compute_keys(closure(), TC, {"lean": "1", "nanoda_bin": "3"})


def test_cycle_shares_a_node_and_missing_dependency_is_refused() -> None:
    c: dict[declcert.Name, declcert.Facts] = {
         ("a",): F("def", "1", "1", frozenset({("a",)}), frozenset({("b",)})),
         ("b",): F("def", "2", "2", frozenset({("b",)}), frozenset({("a",)})),
         ("c",): F("def", "3", "3", frozenset({("c",)}), frozenset({("a",)}))}
    k = declcert.compute_keys(c, TC, PINS)
    assert k[("a",)] == k[("b",)] != k[("c",)]
    c[("d",)] = F("def", "4", "4", frozenset({("d",)}), frozenset({("zz",)}))
    with pytest.raises(declcert.DeclCertError, match="dependency zz of d is not in the closure"):
        declcert.compute_keys(c, TC, PINS)


def _bundle(store: Path, run: str = "r1") -> tuple[Path, dict[declcert.Name, str]]:
    keys = declcert.compute_keys(closure(), TC, PINS)
    hdr: dict[str, object] = {"unit": "u", "run": run, "toolchain": TC, "pins": PINS, "closure_sha256": "e" * 64}
    return declcert.write_bundle(store, REPO, hdr, closure(), keys), keys


def test_bundle_recomputes_and_edits_are_caught(tmp_path: Path) -> None:
    p, _ = _bundle(tmp_path / "s")
    got = declcert.check_bundle(p)
    assert not isinstance(got, str)
    assert got[0]["decl_count"] == 6 and got[0]["schema"] == declcert.SCHEMA
    lines = p.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[-1])
    row["type_hash"] = "edited"
    p.write_text("\n".join(lines[:-1] + [json.dumps(row)]) + "\n", encoding="utf-8")
    bad = declcert.check_bundle(p)
    assert isinstance(bad, str) and "does not recompute" in bad


def test_bundle_folder_inside_the_checkout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(declcert.DeclCertError, match="inside the checkout"):
        _bundle(REPO / "tmp-declcert")
    assert not (REPO / "tmp-declcert").exists()


def _keys(tmp: Path) -> tuple[Path, Path]:
    """A throwaway key and a root whose keys/allowed_signers allows it custodes.declcert/1."""
    key = tmp / "k" / "dc"
    key.parent.mkdir()
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "dc", "-f", str(key)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    root = tmp / "root"
    (root / "keys").mkdir(parents=True)
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
    (root / "keys" / "allowed_signers").write_text(f'dc@test namespaces="custodes.declcert/1" {pub}\n',
                                                   encoding="utf-8")
    return key, root


@needs_ssh
def test_index_reads_only_good_bundles_of_this_run(tmp_path: Path) -> None:
    key, root = _keys(tmp_path)
    p, keys = _bundle(tmp_path / "s")
    assert declcert.Index.load([p], root).bundles == []                   # unsigned: ignored
    sign.sign(p, key, "declcert")
    ix = declcert.Index.load([p], root, "r1")
    assert ix.bundles == [p] and ix.certified(("g",), keys[("g",)]) and ix.certified("T.mk", keys[("T",)])
    assert not ix.certified(("g",), keys[("f",)])                         # same name, other key
    assert declcert.Index.load([p], root, "r2").ignored[0][1].startswith("written in another run")
    sign.sign(p, key, "receipt")                                           # right key, wrong namespace
    assert declcert.Index.load([p], root).ignored[0][1].startswith("signature")
    found, note = declcert.release_findings([("u", {("g",): keys[("g",)]})], declcert.Index.load([p], root))
    assert found[0].startswith("release: declaration bundle not signed") and "0 of 1" in note


def run_g3(tmp: Path, monkeypatch: pytest.MonkeyPatch, extra: str, seen: list[Path]) -> tuple[int, Report]:
    case = tmp / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    with open(case / "target.toml", "a", encoding="utf-8") as fh:
        fh.write(extra)
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp / "alex"))
    orig = g3.cross_check

    def spy(label: str, export: Path, digests: Path, roots: list[g3.Name], rep: Report,
            got: g3.Digests | None = None) -> None:
        c = tmp / f"seen{len(seen)}.ndjson"
        shutil.copyfile(export, c)
        seen.append(c)
        orig(label, export, digests, roots, rep, got=got)

    keep_g3(g3, monkeypatch)
    monkeypatch.setattr(g3, "cross_check", spy)
    # The case is a copy of a G3 fixture outside gates/fixtures with test hooks added, which the G3 preflight
    # rightly refuses in a real target. G3 skips the preflight for fixture targets; this copy is one, so skip it
    # here too. The preflight has its own tests (tests/test_preflight.py).
    def no_preflight(target: Path, argv: list[str], release: bool, fresh: bool, rep: Report) -> None:
        return None
    monkeypatch.setattr(g3, "run_preflight", no_preflight)
    monkeypatch.setattr(sys, "argv", ["g3_replay.py", "--target", str(case / "target.toml")])
    reports: list[Report] = []
    orig_finish = Report.finish

    def keep(self: Report) -> int:
        reports.append(self)
        return orig_finish(self)

    monkeypatch.setattr(Report, "finish", keep)
    return g3.gate(), reports[-1]


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_g3_release_run_certifies_the_cone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, root = _keys(tmp_path)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))
    seen: list[Path] = []
    code, rep = run_g3(tmp_path, monkeypatch, f'release = true\nsigners_root = "{root}"\n', seen)
    assert code == 0, rep.findings
    bundles = sorted((tmp_path / "alex" / "decls").glob("*.jsonl"))
    assert len(bundles) == 1 and sign.sig_path(bundles[0]).is_file()
    got = declcert.check_bundle(bundles[0])
    assert not isinstance(got, str)
    hdr = got[0]
    assert hdr["leanchecker"] == hdr["nanoda"] == "PASS" and hdr["mode"] == "release"
    assert bundles[0].name == f"{hdr['closure_sha256']}.jsonl"
    n = int(str(hdr["decl_count"]))
    assert any(f"imported declarations certified: {n - 5} of {n - 5}, by 1 bundle(s)" in x for x in rep.notes)
    # export_deps on the export the kernels read: big_mod names big; Nat's block holds its constructors
    deps = g3.export_deps(seen[0])
    assert ("big",) in deps[("big_mod",)][1]
    assert {("Nat", "zero"), ("Nat", "succ"), ("Nat", "rec")} <= deps[("Nat",)][0]
    assert all(not (b & d) for b, d in deps.values())
    assert len(deps) == n


@pytest.mark.lean_kernel
@needs_lean
def test_g3_default_run_writes_an_unsigned_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(tmp_path / "no-such-key"))
    code, rep = run_g3(tmp_path, monkeypatch, "", [])
    assert code == 0, rep.findings
    bundles = sorted((tmp_path / "alex" / "decls").glob("*.jsonl"))
    assert len(bundles) == 1 and not sign.sig_path(bundles[0]).exists()
    assert any("declaration bundle" in x and "unsigned: signing key" in x for x in rep.notes)
    assert not any(x.startswith("release:") for x in rep.notes)


@pytest.mark.lean_kernel
@needs_lean
def test_g3_release_run_refuses_an_unsigned_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(tmp_path / "no-such-key"))
    code, rep = run_g3(tmp_path, monkeypatch, 'release = true\nsigners_root = "."\n', [])
    assert code == 1
    assert any(f.startswith("release: declaration bundle not signed") for f in rep.findings)
    assert any(f.startswith("release: imported declarations not certified: ") for f in rep.findings)
