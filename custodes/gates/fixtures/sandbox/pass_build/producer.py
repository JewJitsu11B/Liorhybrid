"""A well-behaved producer: reads the checkout, writes only build output and scratch files."""
import os
from pathlib import Path

assert "GATE G4" in Path("gates/g4_registry.py").read_text()
out = Path("lean/.lake/build/Proj.olean")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("build output\n")
Path(os.environ["TMPDIR"], "scratch.txt").write_text("scratch\n")
print("built")
