"""Run a check script with beartype enforcing every annotation in that script at runtime.

Usage: python3 tools/bt_run.py <script.py> [args...]
The script is imported by its module name through beartype's import hook (beartype.claw.beartype_package),
as are the other modules in its directory, so every annotated function and annotated variable in them is type-checked on every call; third-party libraries
are left alone. A script guarded by `if __name__ == "__main__":` must expose main(), which is then called.
"""
import importlib, os, sys
from beartype import BeartypeConf
from beartype.claw import beartype_packages

path = os.path.abspath(sys.argv[1]); d, name = os.path.split(path); mod = os.path.splitext(name)[0]
sys.path.insert(0, d); sys.argv = sys.argv[1:]
# the script and every sibling module it may import (e.g. falsify/z3/zcommon.py) are checked
local = sorted({mod} | {os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".py") and os.path.splitext(f)[0].isidentifier()})
beartype_packages(local, conf=BeartypeConf())
m = importlib.import_module(mod)
mfile = m.__file__
assert mfile is not None and os.path.samefile(mfile, path), "imported the wrong module"
if "__main__" in open(path, encoding="utf-8").read():
    assert callable(getattr(m, "main", None)), "guarded script must define main()"
    m.main()
