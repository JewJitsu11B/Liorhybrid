"""G0 planted case: run the real check_kan_bounds.py on this case's certs_moderation; G6 must report what it reports."""
import os, subprocess, sys
from pathlib import Path
case = Path(os.environ["CUSTODES_TARGET_ROOT"])   # G6 runs this from a copy; the case root comes from G6
real = case.parents[3] / "python" / "check_kan_bounds.py"
certs = sorted(str(p) for p in (case / "certs_moderation").glob("*.json"))
sys.exit(subprocess.run([sys.executable, str(real), *certs]).returncode)
