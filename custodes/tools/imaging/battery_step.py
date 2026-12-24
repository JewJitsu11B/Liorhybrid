"""The battery step `imaging`: are the decoders the locked ones, and does every imaging entry still come out as recorded?

  battery_step.py [--result FILE]     tools/imaging/preflight_imaging.py, then run_corpus.py --check with the decoders,
                                      then two planted faults, which both programs have to refuse
  battery_step.py --probe             the versions of the installed decoders; exit 2 without the imaging environment

The tests that need a decoder are skipped inside pytest where the environment is missing, and pytest passes. This step
is what shows it: steps.toml asks --probe first, and without the environment the runner reports the step as SKIP with the
setup command, which is never PASS, so the run does not end with 0. CUSTODES_TEST_IMAGING_VENV names another folder for
the environment, as in the tests.

Exit codes: 0 both programs passed and both faults were refused; 1 a refusal or a difference, with its name; 2 not
carried out (no imaging environment). Standard library only; the decoders run in their own interpreter, started with
-I -B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.imaging.preflight_imaging import NotCarriedOut, installed_site, read_lock  # noqa: E402

LOCK, ENTRIES = HERE / "requirements-imaging.lock", HERE / "entries.toml"
# what the two programs run or read; the scope of the step in steps.toml names the same files
FILES = ("python/check_imaging.py", "python/corpus/imaging_budget/split_optimal.meta.toml", "python/custodes_cert/imaging.py",
         "python/custodes_cert/imaging_rules.py", "python/custodes_cert/schema.py", "python/gen_imaging_corpus.py",
         "tools/imaging/battery_step.py", "tools/imaging/entries.toml", "tools/imaging/gen_slides.py", "tools/imaging/measure.py",
         "tools/imaging/preflight_imaging.py", "tools/imaging/readers.py", "tools/imaging/requirements-imaging.lock",
         "tools/imaging/run_corpus.py")
# the entry that a decoder reads, with another largest error
PLANT = ('name = "lossy_tile"', 'M = "154"', 'M = "153"', "DIFFERENCE lossy_tile: M: the file says 153, the run gives 154")
# run_corpus.py --check on another file of entries, in the imaging interpreter
ON_A_COPY = ("import sys; from pathlib import Path; sys.path[:0] = sys.argv[1:3]; import run_corpus as r; "
             "r.gen.ENTRIES = Path(sys.argv[3]); sys.exit(r.check())")


def environment() -> Path:
    return Path(os.environ.get("CUSTODES_TEST_IMAGING_VENV") or Path.home() / ".venvs" / "imaging")


def versions(site: Path) -> str:
    """The installed versions of the packages the lock names, read from the folders pip wrote."""
    found: list[str] = []
    for name, _ in read_lock(LOCK.read_text(encoding="utf-8")):
        found += [f"{name} {p.name.removesuffix('.dist-info').split('-')[1]}" for p in sorted(site.glob(f"{name}-*.dist-info"))]
    return ", ".join(found) or "no locked package"


def program(*command: str | Path) -> tuple[int, list[str]]:
    r = subprocess.run([str(x) for x in command], capture_output=True, text=True, check=False)
    return r.returncode, [*r.stdout.splitlines(), *r.stderr.splitlines()]


def planted(python: Path) -> list[dict[str, object]]:
    """Both programs on a copy with one change: the hash of a wheel in the lock, a number in the entries."""
    with TemporaryDirectory(prefix="imaging_step_") as folder:
        lock, entries = Path(folder) / "other.lock", Path(folder) / "entries.toml"
        text = LOCK.read_text(encoding="utf-8")
        old = re.findall(r"sha256:([0-9a-f]{64})", text)[-1]
        lock.write_text(text.replace(old, old[::-1]), encoding="utf-8")
        head, name, rest = ENTRIES.read_text(encoding="utf-8").partition(PLANT[0])
        entries.write_text(head + name + rest.replace(PLANT[1], PLANT[2], 1), encoding="utf-8")
        runs = [("imaging_lock_names_another_wheel", "REFUSED wheel_changed: ",
                 program(sys.executable, HERE / "preflight_imaging.py", "--venv", python.parents[1], "--lock", lock)),
                ("imaging_entry_with_another_error", PLANT[3],
                 program(python, "-I", "-B", "-c", ON_A_COPY, ROOT, HERE, entries))]
    out: list[dict[str, object]] = []
    for fault, want, (code, lines) in runs:
        why = next((x for x in lines if x.startswith(want)), "")
        out.append({"id": fault, "caught": code == 1 and bool(why), "why": why or f"exit {code}: {lines[-1:]}"})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The decoders, and every imaging entry with them.")
    ap.add_argument("--probe", action="store_true", help="print the versions of the installed decoders and stop")
    ap.add_argument("--result", type=Path)
    args = ap.parse_args(argv)
    try:
        found = versions(installed_site(environment()))
    except NotCarriedOut as e:
        print(e)
        return 2
    print(found)
    if args.probe:
        return 0
    python = environment() / "bin" / "python"
    runs = [program(sys.executable, HERE / "preflight_imaging.py", "--venv", environment()),
            program(python, "-I", "-B", HERE / "run_corpus.py", "--check")]
    lines = [x for _, out in runs for x in out]
    print("\n".join(lines))
    faults = planted(python)
    for f in faults:
        print(f"fault {f['id']}: {'CAUGHT' if f['caught'] else 'MISSED'} - {f['why']}")
    entries = ENTRIES.read_text(encoding="utf-8").count("[[entry]]")
    checked = sum(x.startswith("ok ") for x in runs[1][1])
    npass = sum(x.startswith("ok ") for x in lines)
    good = all(code == 0 for code, _ in runs) and checked == entries > 0 and all(f["caught"] for f in faults)
    code = 0 if good else 1
    print(f"PASS={npass} FAIL={len([c for c, _ in runs if c])}, {checked} of {entries} entries")
    if args.result:
        files = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
        args.result.write_text(json.dumps(
            {"tool": "imaging", "version": found, "command": [sys.executable, "tools/imaging/battery_step.py", *(argv or sys.argv[1:])],
             "scope_actual": {"files": files, "families": ["imaging_decoders"]}, "coverage": {"checked": checked, "in_scope": entries},
             "result": {"pass": npass, "fail": len([c for c, _ in runs if c]), "exit": code}, "faults": faults}, indent=1) + "\n",
            encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
