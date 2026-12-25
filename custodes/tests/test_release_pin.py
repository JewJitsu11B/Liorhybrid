"""The release key's fingerprint pinned outside every checkout (v0.1.8.1 wave 3 "fpr", decision "Option a").

A4 (step 13) trusts the `release@author` line of keys/allowed_signers, which lives in the checkout. The attack this
closes: put an attacker key on that line and sign a release receipt with it. The signature verifies, the principal
is release@author, the receipt's signer field agrees; only the pin outside the checkout tells the keys apart.

Planted cases use throwaway keys in pytest temp folders and a pin file in a private temp folder (never
~/.config/custodes/release.fpr, never a real key): no pin, a pin for another key, the attacker swap, malformed
pins, a pin writable by group or others (file or folder), a pin inside the checkout, and the correct pin (both
pin spellings), which is accepted. Each refusal names its reason. Through the runner: a release run without a pin
or with the attacker swap is refused before any step; `--accept-receipt` refuses a release receipt once the pin
no longer matches; a non-release run is unaffected. The preflight runs the same check for release runs only.
A sabotage that skips the fingerprint comparison is caught here: the swap is then refused only by the later check of
the key inside the signature."""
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
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import release_pin, runner, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests import release_checklist_helper as rch  # noqa: E402  (Phase 0 item 3: launch checklist)

PIN_ENV = "CUSTODES_RELEASE_FPR"
NS = "custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1,custodes.declcert/1"


def keygen(path: Path, kind: str = "ed25519") -> Path:
    """A throwaway key at `path` (no passphrase); returns the path of its public half."""
    extra = ["-b", "2048"] if kind == "rsa" else []
    subprocess.run(["ssh-keygen", "-q", "-t", kind, *extra, "-N", "", "-C", "throwaway", "-f", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return path.with_name(path.name + ".pub")


def lf(key: Path) -> str:
    """`ssh-keygen -lf` of the key's public half, the whole line."""
    return subprocess.run(["ssh-keygen", "-lf", str(key.with_name(key.name + ".pub"))], capture_output=True,
                          text=True, check=True).stdout.strip()


def pub(key: Path) -> str:
    return " ".join(key.with_name(key.name + ".pub").read_text(encoding="utf-8").split()[:2])


class World:
    """A checkout `co` whose allowed_signers names `release_line` as release@author, the keys, and a pin folder."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        d = tmp / "throwaway_keys"
        d.mkdir()
        self.k = {n: d / n for n in ("release", "battery", "attacker")}
        for p in self.k.values():
            keygen(p)
        self.root = tmp / "co"
        (self.root / "keys").mkdir(parents=True)
        self.pins = tmp / "pins"
        self.pins.mkdir(mode=0o700)
        self.pin = self.pins / "release.fpr"
        self.signers("release")

    def signers(self, release_line: str) -> None:
        (self.root / "keys" / "allowed_signers").write_text(
            f'battery@test namespaces="{NS}" {pub(self.k["battery"])}\n'
            f'release@author namespaces="{NS}" {pub(self.k[release_line])}\n', encoding="utf-8")

    def write_pin(self, text: str, mode: int = 0o644, where: Path | None = None) -> Path:
        p = where or self.pin
        p.write_text(text, encoding="utf-8")
        p.chmod(mode)
        return p

    def receipt(self, name: str, key: str) -> Path:
        """A minimal release receipt claiming release@author, signed with the key `key`."""
        p = self.tmp / "receipts" / name / "receipt.json"
        p.parent.mkdir(parents=True)
        p.write_bytes(canonical({"schema": "custodes.receipt/1", "release": True, "signer": "release@author"}).encode())
        sign.sign(p, self.k[key], "receipt")
        return p


def planted_cases(tmp: Path) -> dict[str, str | None]:
    """Every planted case of the pin, by name -> runner.release_receipt_problem (None: accepted). The pin path is
    set here for this process only and restored afterwards."""
    saved = os.environ.get(PIN_ENV)
    w = World(tmp)
    os.environ[PIN_ENV] = str(w.pin)
    chk = runner.release_receipt_problem
    out: dict[str, str | None] = {}
    try:
        good = w.receipt("good", "release")
        out["no_pin"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + "\n")
        out["correct"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]) + "\n")
        out["correct_ssh_keygen_line"] = chk(good, w.root)
        w.write_pin(lf(w.k["battery"]).split()[1] + "\n")
        out["pin_for_another_key"] = chk(good, w.root)
        # the attack: the release line swapped to the attacker key, a receipt signed by that key. Every A4 check
        # passes (signature valid, principal release@author, signer field agrees); only the pin refuses it.
        w.write_pin(lf(w.k["release"]).split()[1] + "\n")
        w.signers("attacker")
        out["attacker_key_on_release_line"] = chk(w.receipt("attack", "attacker"), w.root)
        w.signers("release")
        w.write_pin("SHA256:short\n")
        out["malformed_not_a_fingerprint"] = chk(good, w.root)
        w.write_pin("")
        out["malformed_empty"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + "\n" + lf(w.k["battery"]).split()[1] + "\n")
        out["malformed_two_lines"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + " " + lf(w.k["battery"]).split()[1] + "\n")
        out["malformed_two_fingerprints"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + "\n", mode=0o664)
        out["writable_by_group"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + "\n", mode=0o646)
        out["writable_by_others"] = chk(good, w.root)
        w.write_pin(lf(w.k["release"]).split()[1] + "\n")
        w.pins.chmod(0o770)
        out["folder_writable_by_group"] = chk(good, w.root)
        w.pins.chmod(0o700)
        inside = w.write_pin(lf(w.k["release"]).split()[1] + "\n", where=w.root / "release.fpr")
        os.environ[PIN_ENV] = str(inside)
        out["pin_inside_checkout"] = chk(good, w.root)
    finally:
        if saved is None:
            os.environ.pop(PIN_ENV, None)
        else:
            os.environ[PIN_ENV] = saved
    return out


EXPECTED = {   # planted case -> the named reason it must be refused for (None: accepted)
    "no_pin": release_pin.R_MISSING,
    "correct": None,
    "correct_ssh_keygen_line": None,
    "pin_for_another_key": release_pin.R_DIFFERS,
    "attacker_key_on_release_line": release_pin.R_DIFFERS,
    "malformed_not_a_fingerprint": release_pin.R_MALFORMED,
    "malformed_empty": release_pin.R_MALFORMED,
    "malformed_two_lines": release_pin.R_MALFORMED,
    "malformed_two_fingerprints": release_pin.R_MALFORMED,
    "writable_by_group": release_pin.R_WRITABLE,
    "writable_by_others": release_pin.R_WRITABLE,
    "folder_writable_by_group": release_pin.R_WRITABLE,
    "pin_inside_checkout": release_pin.R_INSIDE,
}


def refused_as_expected(got: dict[str, str | None]) -> bool:
    return all((got[c] is None) if w is None else (got[c] is not None and str(got[c]).startswith(w + ": "))
               for c, w in EXPECTED.items())


def _skip(*a: object, **k: object) -> None:
    return None


def test_planted_pins_refused_for_their_named_reason(tmp_path: Path) -> None:
    got = planted_cases(tmp_path)
    assert set(got) == set(EXPECTED)
    for case, want in EXPECTED.items():
        if want is None:
            assert got[case] is None, f"{case}: refused: {got[case]}"
        else:
            assert str(got[case]).startswith(want + ": "), f"{case}: {got[case]!r}"


def test_the_attacker_receipt_passes_every_a4_check_without_the_pin(tmp_path: Path) -> None:
    """The attack case is a real one: the attacker's receipt is otherwise valid (the A4 checks alone accept it,
    shown here by pinning the attacker's own key), so the pin is what refuses it."""
    w = World(tmp_path)
    w.signers("attacker")
    w.write_pin(lf(w.k["attacker"]).split()[1] + "\n")
    os.environ[PIN_ENV] = str(w.pin)   # restored by conftest's monkeypatch
    assert runner.release_receipt_problem(w.receipt("attack", "attacker"), w.root) is None


@pytest.mark.parametrize("kind", ["ed25519", "rsa", "ecdsa"])
def test_fingerprint_equals_ssh_keygen(kind: str, tmp_path: Path) -> None:
    key = tmp_path / f"throwaway_{kind}"
    keygen(key, kind)
    t, b64 = pub(key).split()
    assert release_pin.fingerprint(t, b64) == lf(key).split()[1]


def test_fingerprint_refuses_a_blob_of_another_type(tmp_path: Path) -> None:
    key = tmp_path / "throwaway"
    keygen(key)
    _, b64 = pub(key).split()
    with pytest.raises(ValueError, match="does not start with its type"):
        release_pin.fingerprint("ssh-rsa", b64)
    with pytest.raises(ValueError, match="not base64"):
        release_pin.fingerprint("ssh-ed25519", "AAAA!!!!")


def test_pin_path_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    assert release_pin.pin_path({}) == Path.home() / ".config" / "custodes" / "release.fpr"
    assert release_pin.pin_path({PIN_ENV: "/x/y.fpr"}) == Path("/x/y.fpr")


# ------------------------------------------------------------------------------------- through the runner

HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def run_world(tmp: Path) -> World:
    w = World(tmp)
    cmd = json.dumps(["{python}", "-c", "pass"])
    body = "".join(f'[[step]]\nid = "g{i}"\ngroup = "Gates"\ntitle = "g{i}"\ndescription = "test"\n'
                   f'command = {cmd}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n\n' for i in range(9))
    (w.root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(w.root)], check=True)
    return w


def go(root: Path, *args: str) -> int:
    return runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), *args])


def test_release_run_without_a_pin_is_refused_before_any_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    w = run_world(tmp_path)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.k["release"]))
    monkeypatch.setenv(PIN_ENV, str(w.pin))   # no file there
    assert go(w.root, "--release") == 2
    assert release_pin.R_MISSING in capsys.readouterr().err
    assert not (w.root / "rep" / "logs" / "g0.log").exists() and not (w.root / "rep" / "receipt.json").exists()


def test_release_run_with_the_attacker_key_swapped_in_is_refused_before_any_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    w = run_world(tmp_path)
    w.write_pin(lf(w.k["release"]).split()[1] + "\n")
    w.signers("attacker")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.k["attacker"]))
    monkeypatch.setenv(PIN_ENV, str(w.pin))
    assert go(w.root, "--release") == 2
    assert release_pin.R_DIFFERS in capsys.readouterr().err
    assert not (w.root / "rep" / "logs" / "g0.log").exists() and not (w.root / "rep" / "receipt.json").exists()


def test_release_run_with_the_pin_writes_an_accepted_receipt_refused_once_the_pin_differs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    w = run_world(tmp_path)
    w.write_pin(lf(w.k["release"]) + "\n")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.k["release"]))
    monkeypatch.setenv(PIN_ENV, str(w.pin))
    assert go(w.root, "--release") == 1          # no compiled release policy here: refused there, receipt written
    assert (w.root / "rep" / "receipt.json").is_file()
    assert runner.accept_receipt(w.root / "rep", w.root) == []
    w.write_pin(lf(w.k["battery"]).split()[1] + "\n")          # the pin now names another key
    probs = runner.accept_receipt(w.root / "rep", w.root)
    assert any(p.startswith(release_pin.R_DIFFERS + ": ") for p in probs), probs
    assert runner.main(["--root", str(w.root), "--accept-receipt", str(w.root / "rep")]) == 1


def test_write_time_check_refuses_when_the_pin_changes_during_the_run(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """The early check fooled (made to pass): the receipt check at write time still compares with the pin, so no
    release receipt is written."""
    rch.provide(tmp_path, monkeypatch)   # a valid launch checklist (Phase 0 item 3)
    w = run_world(tmp_path)
    w.write_pin(lf(w.k["battery"]).split()[1] + "\n")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.k["release"]))
    monkeypatch.setenv(PIN_ENV, str(w.pin))
    real = release_pin.problem
    calls = {"n": 0}

    def first_call_passes(root: Path, env: object = None) -> tuple[str, str] | None:
        calls["n"] += 1
        return None if calls["n"] == 1 else real(root)
    monkeypatch.setattr(release_pin, "problem", first_call_passes)
    assert go(w.root, "--release") == 1
    doc = json.loads((w.root / "rep" / "report.json").read_text(encoding="utf-8"))
    assert str(doc["bottom_line"]).startswith(f"RELEASE REFUSED: {release_pin.R_DIFFERS}"), doc["bottom_line"]
    assert not (w.root / "rep" / "receipt.json").exists() and not (w.root / ".custodiet" / "receipt.json").exists()


def test_non_release_run_needs_no_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = run_world(tmp_path)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.k["battery"]))
    monkeypatch.setenv(PIN_ENV, str(w.pin))   # no file there
    assert go(w.root, "--steps", "g1") == 0
    assert runner.accept_receipt(w.root / "rep", w.root) == []


# ---------------------------------------------------------------------------------------------- preflight

def test_preflight_runs_the_pin_check_for_release_runs_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path)
    for name in ("check_toolchain", "check_binaries", "check_keys", "check_tree", "check_resources",
                 "check_timeouts", "check_flags", "check_git_maint", "check_docs"):
        monkeypatch.setattr(pf, name, _skip)
    env = {PIN_ENV: str(w.pin), "PATH": os.environ.get("PATH", "")}
    names = [c.name for c in pf.general_checks(pf.RunPlan(root=w.root, release=False, env=env))]
    assert "release pin" not in names
    got = {c.name: c for c in pf.general_checks(pf.RunPlan(root=w.root, release=True, env=env))}
    assert got["release pin"].findings and got["release pin"].findings[0].startswith(pf.R_PIN_MISSING + ": ")
    w.write_pin(lf(w.k["release"]).split()[1] + "\n")
    got = {c.name: c for c in pf.general_checks(pf.RunPlan(root=w.root, release=True, env=env))}
    assert got["release pin"].ok, got["release pin"].findings


# ----------------------------------------------------------------------------------------------- sabotage

COMPARISON = "    if got != pinned:\n"


def run_cases(py: Path, tmp: Path) -> dict[str, str | None]:
    """planted_cases run in a fresh interpreter against the package at `py`."""
    tmp.mkdir()
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "import test_release_pin as t; print(json.dumps(t.planted_cases(Path(sys.argv[2]))))")
    env = dict(os.environ, CUSTODES_SABOTAGE_PY=str(py), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "tests"), str(tmp)], env=env, capture_output=True,
                       text=True, check=False, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got: dict[str, str | None] = json.loads(r.stdout.strip().splitlines()[-1])
    return got


def test_sabotage_skipping_the_fingerprint_comparison_is_caught(tmp_path: Path) -> None:
    top = tmp_path / "custodes_sabotage_tmp"
    shutil.copytree(REPO / "python" / "custodes_cert", top / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    try:
        assert refused_as_expected(run_cases(top, tmp_path / "control"))
        src = top / "custodes_cert" / "release_pin.py"
        text = src.read_text(encoding="utf-8")
        assert text.count(COMPARISON) == 1
        src.write_text(text.replace(COMPARISON, "    if False:   # sabotage: fingerprint comparison skipped\n"),
                       encoding="utf-8")
        got = run_cases(top, tmp_path / "sabotaged")
        assert not refused_as_expected(got)                       # the planted-case test would fail: caught
        # the key inside the signature is compared with the pin too, so the second check still refuses both
        for case in ("attacker_key_on_release_line", "pin_for_another_key"):
            assert str(got[case]).startswith(release_pin.R_OTHER_KEY + ": "), got[case]
    finally:
        shutil.rmtree(top)
    assert not top.exists()
