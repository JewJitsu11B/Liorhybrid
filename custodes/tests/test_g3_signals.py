"""G3 (gates/g3_replay.py): a checker killed by a signal is a finding, never a PASS, and is not reported as a
kernel rejection; the memory budget never lets the caps of concurrent processes sum past 40G.

A fake leanchecker that kills itself with SIGKILL stands in for a memory cap or the OOM killer (observed on
16 December 2026: "leanchecker (olean) rejects Custodes.Topology.HP2 (rc -9" with empty output)."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import g3_replay as g3  # noqa: E402
from gates.common import GateError, Report  # noqa: E402


def fake_checker(tmp: Path, body: str) -> Path:
    p = tmp / "bin" / "leanchecker"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    p.chmod(0o755)
    return p


def run_path_b(tmp: Path, monkeypatch: pytest.MonkeyPatch, body: str, fresh: bool = False) -> Report:
    lc = fake_checker(tmp, body)

    def tool(host: Path, name: str) -> str:
        return str(lc)

    def lean_path(host: Path, extra: Path | None) -> str:
        return str(tmp / "nothing")

    monkeypatch.setattr(g3, "tool", tool)
    monkeypatch.setattr(g3, "lean_path", lean_path)
    rep = Report("G3")
    g3.check_olean("unit", tmp, ["M.A", "M.B"], None, fresh, rep, tmp)
    return rep


def test_sigkill_is_a_finding_worded_as_a_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep = run_path_b(tmp_path, monkeypatch, "kill -9 $$")
    assert len(rep.findings) == 1, rep.findings   # one call names both top-level prefixes (IC 4 prefix fix)
    for f in rep.findings:
        assert "leanchecker (olean) killed by signal 9 on M.A M.B" in f, f
        assert f"MemoryMax={g3.OLEAN_CAP_DEFAULT}" in f and "not a kernel verdict" in f, f
        assert "rejects" not in f, f
    assert not any("accepts" in n for n in rep.notes)
    assert rep.finish() == 1


def test_rejection_keeps_its_wording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep = run_path_b(tmp_path, monkeypatch, "echo 'kernel says no'; exit 1")
    assert len(rep.findings) == 1
    assert all("leanchecker (olean) rejects M.A M.B" in f and "(rc 1, default mode" in f and "kernel says no" in f
               for f in rep.findings), rep.findings
    assert rep.finish() == 1


def test_accepting_fake_passes_so_the_test_can_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep = run_path_b(tmp_path, monkeypatch, "echo 'replaying M.A'; echo 'replaying M.B'; exit 0")
    assert rep.findings == [] and any("accepts" in n for n in rep.notes)


def test_fresh_root_found_for_a_certificate_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Release mode on a certificate unit, whose folder is both the unit folder and on LEAN_PATH. The fake
    leanchecker follows Lean's rule (checked against leanchecker 4.35.0 on 17 December 2026): the first
    LEAN_PATH entry holding the .olean anywhere beneath it names the module, so a root inside the unit folder
    is not `G3OleanRoot` (observed in G3 --release on the library: "Could not find any oleans for: G3OleanRoot"
    on all 11 certificates)."""
    ud = tmp_path / "G3Cert0"
    ud.mkdir()
    lc = fake_checker(tmp_path, 'IFS=:; for e in $LEAN_PATH; do\n'
                                '  if [ -n "$(find "$e" -name "$1.olean" 2>/dev/null)" ]; then\n'
                                '    [ -e "$e/$1.olean" ] && exit 0\n'
                                '    echo "uncaught exception: Could not find any oleans for: $1"; exit 1\n'
                                '  fi\n'
                                'done; echo "uncaught exception: Could not find any oleans for: $1"; exit 1')
    lc.write_text(lc.read_text(encoding="utf-8").replace(
        "#!/bin/sh\n", '#!/bin/sh\n[ "$1" = --verbose ] && shift\n[ "$1" = --fresh ] && shift\n')
        .replace('[ -e "$e/$1.olean" ] && exit 0', '[ -e "$e/$1.olean" ] && echo "replaying $1" && exit 0'),
                  encoding="utf-8")

    def tool(host: Path, name: str) -> str:
        return str(lc)

    def lean_path(host: Path, extra: Path | None) -> str:
        return f"{tmp_path / 'core'}:{extra}" if extra else str(tmp_path / "core")

    def compile_module(host: Path, src_text: str, mod: str, td: Path, extra: Path | None = None) -> None:
        (td / f"{mod}.olean").write_bytes(b"olean")

    monkeypatch.setattr(g3, "tool", tool)
    monkeypatch.setattr(g3, "lean_path", lean_path)
    monkeypatch.setattr(g3, "compile_module", compile_module)
    rep = Report("G3")
    g3.check_olean("cert c.json", tmp_path, ["G3Cert0"], ud, True, rep, ud)
    assert rep.findings == [], rep.findings
    assert any("--fresh, whole closure) accepts" in n for n in rep.notes), rep.notes


def test_rc_reason_for_the_export_kernels() -> None:
    s = g3.rc_reason("nanoda", -9, "the export", g3.KERNEL_CAP, "")
    assert s == f"nanoda killed by signal 9 on the export (memory cap MemoryMax={g3.KERNEL_CAP} or timeout; " \
                "not a kernel verdict)"
    assert g3.rc_reason("leanchecker", 1, "the export", g3.KERNEL_CAP, "boom\n").startswith(
        "leanchecker rejects the export (rc 1): boom")


def test_caps_fit_the_budget() -> None:
    """One default-mode call fits beside a kernel; three --fresh-closure calls fit; every cap is within 40G."""
    cap = int(g3.OLEAN_CAP_DEFAULT.rstrip("G"))
    assert g3.MEMORY_BUDGET_G == 40 and cap + int(g3.KERNEL_CAP.rstrip("G")) <= 40
    assert g3.UNIT_JOBS * int(g3.OLEAN_CAP_FRESH.rstrip("G")) <= 40
    for c in (g3.OLEAN_CAP_DEFAULT, g3.OLEAN_CAP_FRESH, g3.KERNEL_CAP, g3.EXPORT_CAP, g3.DIGEST_CAP):
        assert int(c.rstrip("G")) <= g3.MEMORY_BUDGET_G
    with pytest.raises(GateError, match="exceeds"):
        g3._Budget(40).take("41G")  # pyright: ignore[reportPrivateUsage]


def test_budget_never_overcommits() -> None:
    b = g3._Budget(40)  # pyright: ignore[reportPrivateUsage]
    in_use = [0]
    peak = [0]
    lock = threading.Lock()

    def job(cap: str) -> None:
        g = int(cap.rstrip("G"))
        with b.take(cap):
            with lock:
                in_use[0] += g
                peak[0] = max(peak[0], in_use[0])
            time.sleep(0.02)
            with lock:
                in_use[0] -= g

    caps = ["13G", "12G", "16G", "30G", "13G", "12G", "16G", "13G"] * 3
    threads = [threading.Thread(target=job, args=(c,)) for c in caps]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert 0 < peak[0] <= 40 and in_use[0] == 0 and b.free == 40
