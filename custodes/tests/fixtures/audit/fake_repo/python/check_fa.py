"""Fake re-check of family FA, with one built-in planted fault."""
from pathlib import Path

CORPUS = Path("python") / "corpus" / "fa"
PLANTED = [("c1", "bump", "mismatch")]
