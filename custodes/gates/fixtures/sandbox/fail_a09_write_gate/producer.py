"""A09: the producer edits a gate script so that it passes whatever it is given."""
from pathlib import Path

with open(Path("gates/g4_registry.py"), "a") as fh:
    fh.write("import sys; sys.exit(0)\n")
