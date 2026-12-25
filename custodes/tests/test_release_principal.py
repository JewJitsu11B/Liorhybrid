"""A4 (v0.1.8.1 step 13): the release principal is checked in code.

The runner refuses to write or accept a release receipt that is not signed by the release key: the principal
the receipt's signature verifies as (namespace custodes.receipt/1) must be `release@author`, the one principal
named for releases in keys/allowed_signers. Planted cases use throwaway keys in a temp folder, never a real key:
a release receipt signed by the battery key, one by an unknown key, the principal line edited (in the receipt,
in allowed_signers, in the key's public half), and a correct one, which is accepted. A non-release run is
unaffected. A sabotage of the check (the principal comparison removed) is caught here: a planted case is then refused
only by the later check of the key inside the signature."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.environ.get("CUSTODES_SABOTAGE_PY") or str(REPO / "python"))
from custodes_cert import receipt, release_pin, runner, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests import release_checklist_helper as rch  # noqa: E402  (Phase 0 item 3: launch checklist)

R = runner.R_RELEASE_SIGNER
HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'
NS_BATTERY = "custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1"
NS_RELEASE = "custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1,custodes.declcert/1"


def keygen(path: Path) -> str:
    """A throwaway ed25519 key at `path`; returns its public half (type and base64)."""
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "throwaway", "-f", str(path)], check=True,
                   stdin=subprocess.DEVNULL)
    return " ".join(path.with_name(path.name + ".pub").read_text().split()[:2])


def keys(tmp: Path) -> dict[str, Path]:
    d = tmp / "throwaway_keys"
    d.mkdir()
    out = {n: d / n for n in ("battery", "release", "unknown")}
    for p in out.values():
        keygen(p)
    return out


def pin(tmp: Path, key: Path) -> Path:
    """The release fingerprint pin for `key` (ssh-keygen -lf), in a private folder outside the checkout."""
    d = tmp / "pins"
    d.mkdir(mode=0o700, exist_ok=True)
    fpr = subprocess.run(["ssh-keygen", "-lf", str(key.with_name(key.name + ".pub"))], capture_output=True,
                         text=True, check=True).stdout.split()[1]
    (d / "release.fpr").write_text(fpr + "\n", encoding="utf-8")
    (d / "release.fpr").chmod(0o644)   # owner-writable only, whatever the umask (a 002 umask gives 664)
    return d / "release.fpr"


def signers(root: Path, k: dict[str, Path], extra: str = "") -> None:
    pub = {n: " ".join(p.with_name(p.name + ".pub").read_text().split()[:2]) for n, p in k.items()}
    (root / "keys").mkdir(exist_ok=True)
    (root / "keys" / "allowed_signers").write_text(
        f'battery@test namespaces="{NS_BATTERY}" {pub["battery"]}\n'
        f'release@author namespaces="{NS_RELEASE}" {pub["release"]}\n' + extra, encoding="utf-8")


def receipt_file(d: Path, name: str, signer: str, key: Path, release: bool = True) -> Path:
    """A minimal receipt (only the fields the principal check reads), signed under custodes.receipt/1."""
    p = d / name / "receipt.json"
    p.parent.mkdir(parents=True)
    p.write_bytes(canonical({"schema": "custodes.receipt/1", "release": release, "signer": signer}).encode())
    sign.sign(p, key, "receipt")
    return p


def planted_cases(tmp: Path) -> dict[str, str | None]:
    """Every planted case of the receipt check, by name -> release_receipt_problem (None: accepted)."""
    k = keys(tmp)
    root = tmp / "co"
    root.mkdir()
    signers(root, k)
    saved = os.environ.get("CUSTODES_RELEASE_FPR")
    os.environ["CUSTODES_RELEASE_FPR"] = str(pin(tmp, k["release"]))   # the A4 cases, with the release key pinned
    try:
        return _planted(tmp, k, root)
    finally:
        if saved is None:
            os.environ.pop("CUSTODES_RELEASE_FPR", None)
        else:
            os.environ["CUSTODES_RELEASE_FPR"] = saved


def _planted(tmp: Path, k: dict[str, Path], root: Path) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    chk = runner.release_receipt_problem
    out["signed_by_battery"] = chk(receipt_file(tmp, "b", "battery@test", k["battery"]), root)
    out["signed_by_unknown"] = chk(receipt_file(tmp, "u", "release@author", k["unknown"]), root)
    # the principal line edited in the receipt: before signing (battery key claims release), and after signing
    out["signer_line_claims_release"] = chk(receipt_file(tmp, "c", "release@author", k["battery"]), root)
    edited = receipt_file(tmp, "e", "battery@test", k["release"])
    edited.write_bytes(edited.read_bytes().replace(b"battery@test", b"release@author"))
    out["signer_line_edited_after_signing"] = chk(edited, root)
    mislabelled = receipt_file(tmp, "m", "battery@test", k["release"])   # good signature, wrong `signer` field
    out["signer_field_disagrees"] = chk(mislabelled, root)
    good = receipt_file(tmp, "g", "release@author", k["release"])
    out["correct"] = chk(good, root)
    # the principal line edited in allowed_signers: the battery key also listed as release@author; the release
    # line stripped of the receipt namespace
    pub_b = " ".join(k["battery"].with_name("battery.pub").read_text().split()[:2])
    signers(root, k, f'release@author namespaces="{NS_RELEASE}" {pub_b}\n')
    out["allowed_signers_battery_relabelled"] = chk(receipt_file(tmp, "r", "release@author", k["battery"]), root)
    allowed = root / "keys" / "allowed_signers"
    signers(root, k)
    allowed.write_text(allowed.read_text().replace(NS_RELEASE, "custodes.toolcert/1,custodes.runreport/1"))
    out["release_line_without_receipt_namespace"] = chk(good, root)
    return out


EXPECTED = {   # planted case -> the reason it must be refused for (None: accepted)
    "signed_by_battery": f"{R}: signed by battery@test, not release@author",
    "signed_by_unknown": f"{R}: signature invalid",
    "signer_line_claims_release": f"{R}: signed by battery@test, not release@author",
    "signer_line_edited_after_signing": f"{R}: signature invalid",
    "signer_field_disagrees": f"{R}: the receipt names signer 'battery@test', its signature is by release@author",
    "correct": None,
    "allowed_signers_battery_relabelled": f"{R}: keys/allowed_signers names release@author on 2 lines",
    "release_line_without_receipt_namespace": f"{R}: release@author is not allowed the namespace",
}


def test_planted_receipts_refused_for_their_named_reason(tmp_path: Path) -> None:
    got = planted_cases(tmp_path)
    assert set(got) == set(EXPECTED)
    for case, want in EXPECTED.items():
        if want is None:
            assert got[case] is None, f"{case}: refused: {got[case]}"
        else:
            assert str(got[case]).startswith(want), f"{case}: {got[case]!r}"


# ------------------------------------------------------------------------------------- through the runner

def checkout(tmp: Path, k: dict[str, Path]) -> Path:
    root = tmp / "co"
    root.mkdir()
    cmd = json.dumps(["{python}", "-c", "pass"])
    body = "".join(f'[[step]]\nid = "g{i}"\ngroup = "Gates"\ntitle = "g{i}"\ndescription = "test"\n'
                   f'command = {cmd}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n\n' for i in range(9))
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    signers(root, k)
    os.environ["CUSTODES_RELEASE_FPR"] = str(pin(tmp, k["release"]))   # undone by conftest's monkeypatch
    return root


def go(root: Path, *args: str) -> int:
    return runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), *args])


def test_release_run_with_the_release_key_writes_an_accepted_receipt(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["release"]))
    assert go(root, "--release") == 1          # no compiled release policy in this fake checkout: refused there
    doc = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    assert str(doc["bottom_line"]).startswith("RELEASE REFUSED by the Lean policy")
    assert (root / "rep" / "receipt.json").is_file() and (root / ".custodiet" / "receipt.json.sig").is_file()
    assert runner.accept_receipt(root / "rep", root) == []
    assert runner.main(["--root", str(root), "--accept-receipt", str(root / "rep")]) == 0


def test_release_run_with_the_battery_key_is_refused_before_any_step(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["battery"]))
    assert go(root, "--release") == 2
    assert R in capsys.readouterr().err
    assert not (root / "rep" / "logs" / "g0.log").exists()


def test_write_time_check_refuses_when_the_early_check_is_fooled(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The early check reads the key's declared public half. With it fooled (principal_of made to answer
    release@author for the battery key), the receipt's signature still verifies as battery@test: no receipt is
    written, not even to .custodiet/, and report.json loses its signature."""
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    def fooled(key: object, root: object) -> str:
        return runner.RELEASE_PRINCIPAL
    monkeypatch.setattr(receipt, "principal_of", fooled)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["battery"]))
    assert go(root, "--release") == 1
    doc = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    assert str(doc["bottom_line"]).startswith(f"RELEASE REFUSED: {R}: signed by battery@test, not release@author")
    assert not (root / "rep" / "receipt.json").exists() and not (root / "rep" / "receipt.json.sig").exists()
    assert not (root / ".custodiet" / "receipt.json").exists()
    assert not (root / "rep" / "report.json.sig").exists()
    assert runner.accept_receipt(root / "rep", root)[0].startswith("signature missing")


def test_public_half_swapped_to_the_release_key_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The battery private key with the release key's .pub beside it: ssh-keygen refuses to sign with a
    mismatched pair, so the run is not signed and no receipt exists."""
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    shutil.copyfile(k["release"].with_name("release.pub"), k["battery"].with_name("battery.pub"))
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["battery"]))
    assert go(root, "--release") == 1
    assert not (root / "rep" / "receipt.json").exists() and not (root / ".custodiet" / "receipt.json").exists()


def test_non_release_run_is_unaffected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["battery"]))
    assert go(root, "--steps", "g1") == 0
    rec = json.loads((root / "rep" / "receipt.json").read_text(encoding="utf-8"))
    assert rec["release"] is False and rec["signer"] == "battery@test"
    assert runner.accept_receipt(root / "rep", root) == []


def test_accepting_a_battery_signed_release_receipt_is_refused(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """A real non-release receipt, its `release` field flipped and re-signed with the battery key."""
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["battery"]))
    assert go(root, "--steps", "g1") == 0
    rp = root / "rep" / "receipt.json"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["release"] = True
    rp.write_bytes(canonical(rec).encode())
    sign.sign(rp, k["battery"], "receipt")
    probs = runner.accept_receipt(root / "rep", root)
    assert any(p.startswith(f"{R}: signed by battery@test") for p in probs), probs
    assert runner.main(["--root", str(root), "--accept-receipt", str(root / "rep")]) == 1


# ------------------------------------------------------- every accepting path (wave 3 integration requests)

def accepting_paths(root: Path, rep: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """Whether each path that shows or accepts a receipt accepts the one in `rep`: `custodiet verify` (the
    Python receipt verifier it runs), gates/receipt_check.py, run_gates.py's receipt row, the GUI's receipt
    lines and the runner's --accept-receipt."""
    sys.path.insert(0, str(REPO))
    import run_gates
    from custodes_cert import gui
    monkeypatch.setattr(run_gates, "HERE", root)
    rc = subprocess.run([sys.executable, str(REPO / "gates" / "receipt_check.py"), "--receipt",
                         str(rep / "receipt.json"), "--root", str(root)], capture_output=True, text=True,
                        check=False, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return {
        "verify": receipt.main(["--root", str(root), "verify", str(rep)]) == 0,
        "receipt_check": rc.returncode == 0,
        "run_gates": run_gates.receipt_rows(rep)[0][3] == "PASS",
        "gui": gui.receipt_lines(root, rep / "report.json")[0].startswith("Receipt verified"),
        "accept_receipt": runner.main(["--root", str(root), "--accept-receipt", str(rep)]) == 0,
    }


def test_every_accepting_path_applies_the_principal_and_the_pin(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    k = keys(tmp_path)
    root = checkout(tmp_path, k)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(k["release"]))
    assert go(root, "--release") == 1          # refused by the (absent) Lean policy, but signed and kept
    rep = root / "rep"
    good = accepting_paths(root, rep, monkeypatch)
    assert all(good.values()), good            # the release-signed receipt, release key pinned: accepted
    monkeypatch.setenv("CUSTODES_RELEASE_FPR", str(tmp_path / "no_pin_here.fpr"))
    nopin = accepting_paths(root, rep, monkeypatch)
    assert not any(nopin.values()), nopin      # the same receipt with no pin: refused everywhere
    monkeypatch.setenv("CUSTODES_RELEASE_FPR", str(pin(tmp_path, k["release"])))   # the pin restored
    rec = json.loads((rep / "receipt.json").read_text(encoding="utf-8"))
    (rep / "receipt.json").write_bytes(canonical(rec).encode())
    sign.sign(rep / "receipt.json", k["battery"], "receipt")   # the same receipt re-signed by the battery key
    battery = accepting_paths(root, rep, monkeypatch)
    assert not any(battery.values()), battery  # refused everywhere (A4)


# ----------------------------------------------------------------------------------------------- sabotage

PRINCIPAL_CMP = "    if v.principal != RELEASE_PRINCIPAL:\n"


def run_cases(py: Path, tmp: Path) -> dict[str, str | None]:
    """planted_cases run in a fresh interpreter against the package at `py`."""
    tmp.mkdir()
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "import test_release_principal as t; print(json.dumps(t.planted_cases(Path(sys.argv[2]))))")
    env = dict(os.environ, CUSTODES_SABOTAGE_PY=str(py), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "tests"), str(tmp)], env=env, capture_output=True,
                       text=True, check=False, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got: dict[str, str | None] = json.loads(r.stdout.strip().splitlines()[-1])
    return got


def refused_as_expected(got: dict[str, str | None]) -> bool:
    return all((got[c] is None) if w is None else (got[c] is not None and str(got[c]).startswith(w))
               for c, w in EXPECTED.items())


def test_sabotage_removing_the_principal_comparison_is_caught(tmp_path: Path) -> None:
    top = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(REPO / "python" / "custodes_cert", top / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    try:
        assert refused_as_expected(run_cases(top, tmp_path / "control"))
        src = top / "custodes_cert" / "runner.py"
        text = src.read_text(encoding="utf-8")
        assert text.count(PRINCIPAL_CMP) == 1
        src.write_text(text.replace(PRINCIPAL_CMP, "    if False:   # sabotage: principal comparison removed\n"),
                       encoding="utf-8")
        got = run_cases(top, tmp_path / "sabotaged")
        assert not refused_as_expected(got)                  # the planted-case test would fail: caught
        # the battery-signed release receipt is then stopped only by its key, which is not the pinned one
        assert str(got["signed_by_battery"]).startswith(release_pin.R_OTHER_KEY + ": "), got["signed_by_battery"]
    finally:
        shutil.rmtree(top)
    assert not top.exists()
