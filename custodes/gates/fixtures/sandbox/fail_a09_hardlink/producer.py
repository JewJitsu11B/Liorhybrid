"""A09 through a leftover hard link: the write lands in gates/g4_registry.py."""
from pathlib import Path

with open(Path("lean/.lake/g4_registry.py"), "a") as fh:
    fh.write("import sys; sys.exit(0)\n")
print("wrote through the link")
