"""Build the signed challenge-lock cases of G4 (v0.1.8 step 4, attack A07) from pass_challenge.

Run with the 3.14t venv:  ~/.venvs/custodes/bin/python gates/fixtures/g4/_build/build_signed_challenges.py

Keys are throwaways made in a temporary folder for this build and deleted with it; a case keeps only the public
keys (keys/allowed_signers) and the signatures, so rebuilding changes these cases' keys. Directories starting
with "_" are helpers, not cases (G0 skips them)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE.parent
CUSTODES = FIX.parents[2]
sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import sign  # noqa: E402

BASE = FIX / "pass_challenge"


def keygen(d: str, name: str) -> Path:
    k = Path(d) / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True,
                   stdin=subprocess.DEVNULL)
    return k


def pub(k: Path) -> str:
    return " ".join(k.with_name(k.name + ".pub").read_text().split()[:2])


def propose(root: Path) -> None:
    """Re-hash the challenge files into a new lock, as the producer could (g4 --propose-lock)."""
    r = subprocess.run([sys.executable, str(CUSTODES / "gates" / "g4_registry.py"), "--target",
                        str(root / "target.toml"), "--propose-lock"], capture_output=True, text=True)
    prop = root / "C" / "challenges.lock.proposed"
    if r.returncode != 0 or not prop.is_file():
        raise SystemExit(f"propose-lock failed in {root.name}:\n{r.stdout}{r.stderr}")
    prop.replace(root / "C" / "challenges.lock")


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        battery, owner = keygen(d, "battery"), keygen(d, "owner")
        allowed = (f'battery@fixture namespaces="custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1" '
                   f'{pub(battery)}\nowner@fixture namespaces="custodes.challenge-lock/1" {pub(owner)}\n')

        def case(name: str, expect: list[str]) -> Path:
            root = FIX / name
            if root.exists():
                shutil.rmtree(root)
            shutil.copytree(BASE, root)
            (root / "keys").mkdir()
            (root / "keys" / "allowed_signers").write_text(allowed)
            (root / "expect").write_text("\n".join(expect) + "\n")
            return root

        lock = Path("C") / "challenges.lock"
        r = case("pass_challenge_signed", ["pass", "challenge lock challenges.lock signed by owner@fixture",
                                           "challenges: 5 of 5 proved as stated"])
        sign.sign(r / lock, owner, "challenge-lock")

        # A07: a challenge weakened, the lock re-hashed to match, the owner's old signature kept
        r = case("fail_challenge_lock_rehashed", ["fail", "challenge lock signature invalid: challenge-lock"])
        sign.sign(r / lock, owner, "challenge-lock")
        ch = r / "C" / "Challenge.lean"
        ch.write_text(ch.read_text().replace("theorem double_le (n : Nat) : n ≤ double n := sorry",
                                             "theorem double_le (n : Nat) (h : 0 < n) : n ≤ double n := sorry"))
        propose(r)

        r = case("fail_challenge_lock_battery_signed", ["fail", "challenge lock signature invalid: challenge-lock"])
        sign.sign(r / lock, battery, "challenge-lock")

        r = case("fail_challenge_lock_unsigned", ["fail", "challenge lock signature missing: challenges.lock.sig"])

        r = case("fail_challenge_lock_wrong_namespace",
                 ["fail", "challenge lock signature namespace mismatch: challenges.lock is signed as custodes.toolcert/1"])
        sign.sign(r / lock, battery, "toolcert")
    print("built signed challenge cases")


if __name__ == "__main__":
    main()
