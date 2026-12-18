#!/usr/bin/env python3
"""tools/incidents.py: the incident log (A5) from a checkout, without installing the package.

    tools/incidents.py report | seed | check | add ... | capture ...

The same as `python -m custodes_cert.incidents` with this checkout's python/ first on the path; see
python/custodes_cert/incidents.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from custodes_cert import incidents  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(incidents.main(sys.argv[1:]))
