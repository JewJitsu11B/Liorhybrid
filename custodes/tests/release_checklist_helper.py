"""A valid METT-TC launch checklist for tests that run the runner with --release (Phase 0 item 3).

The runner refuses a release run without one (python/custodes_cert/launchcheck.py). Tests that exercise other parts
of a release run (signing, the release principal, the pin) call `provide` to name a valid checklist through
$CUSTODES_RELEASE_CHECKLIST. Their checkouts have no commit, so `provide` stubs the commit lookup with a fixed id
and writes the checklist for that id; tests/test_release_checklist.py tests the real lookup and every refusal. The
smoke receipt a release launch also needs (v0.1.9.1) is stubbed as passed for the same reason."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from custodes_cert import launchcheck, smoke

SECTIONS = ("Mission", "Enemy", "Terrain", "Troops", "Time", "Civil")
SOPS: dict[str, object] = {
    "mett_tc": list(SECTIONS), "max_age_hours": 12,
    "sops": [{"id": "SOP-REL", "title": "Release launch", "trigger": r"custodes_cert\.runner\b[^|;&]*--release",
              "obligations": {"REL-KEYS": "keys by path only", "REL-OWNER": "owner decisions quoted"}},
             {"id": "SOP-MERGE", "title": "Merge", "trigger": r"gh\s+pr\s+merge", "obligations": {"MRG-CI": "green"}}],
}
STUB_COMMIT = "c0ffee" + "0" * 34


def checklist(d: Path, commit: str, created: float | None = None, extra: str = "") -> Path:
    """sops.json and chk_release.md in `d`: a checklist for `commit`, made at `created` (default now)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "sops.json").write_text(json.dumps(SOPS), encoding="utf-8")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(created if created is not None else time.time()))
    body = "".join(f"## {s}\nThis section states the {s.lower()} of the release launch in full.\n\n" for s in SECTIONS)
    text = (f"SOP: SOP-REL\nCOMMIT: {commit[:9]}\nCREATED: {stamp}\n\n# Checklist\n\n{body}"
            "- [REL-KEYS] GO: release key and pin checked by path only, never read.\n"
            '- [REL-OWNER] OWNER: "launch the signed battery" 2026-12-19\n' + extra)
    p = d / "chk_release.md"
    p.write_text(text, encoding="utf-8")
    return p


def provide(tmp: Path, mp: pytest.MonkeyPatch) -> Path:
    def stub_head(root: Path) -> str:
        return STUB_COMMIT

    def lane_passed(root: Path, path: Path | None, env: object = None) -> list[str]:
        return []

    mp.setattr(launchcheck, "head_commit", stub_head)
    mp.setattr(smoke, "release_problems", lane_passed)   # the smoke receipt is tested in tests/test_fail_closed.py
    p = checklist(tmp / "launch_checklist", STUB_COMMIT)
    mp.setenv(launchcheck.CHECKLIST_ENV, str(p))
    return p
