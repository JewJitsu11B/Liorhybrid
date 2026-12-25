"""Names, places and form of the transient sabotage copies (*_sabotage_tmp) that fault tools and tests write.

Every name carries a tag unique to the run that writes it: $CUSTODES_SABOTAGE_TAG when set (tests/conftest.py sets
it once per pytest process, so the tools that test starts share it), else `p<pid>`. Two suites running side by
side (the claw suite and pytest_lean, or a fault tool inside the self-test) therefore never write, read or
delete each other's copies, and a check that its own copies are gone looks only for its own tag. The suffix
`_sabotage_tmp` stays last in the stem, so every exclusion that matches `_sabotage_tmp` still matches.

A weakened Python file is never written into the checkout (v0.1.9): any step that listed the sources while it was
there (the type checkers' scope, the partition check, a snapshot) saw a file that was gone a moment later. The copy
goes to `outside()`, a temporary folder of this process, as the text `stub()` makes: it runs the weakened source
under the original's `__file__`, so a script that finds its inputs from its own location still finds them.
`refuse_in(root)` makes a write of such a copy into the checkout an error.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ENV = "CUSTODES_SABOTAGE_TAG"
_dirs: list[Path] = []      # this process's temporary folder, made on first use
_guarded: set[str] = set()  # the roots refuse_in already protects in this process


def tag() -> str:
    """The tag of this run's sabotage copies."""
    return os.environ.get(ENV) or f"p{os.getpid()}"


def stem(base: str) -> str:
    """`base` made unique to this run: `<base>_<tag>_sabotage_tmp` (a file stem or a module name's last part)."""
    return f"{base}_{tag()}_sabotage_tmp"


def name(base: str, suffix: str = ".py") -> str:
    """A file name for a sabotage copy of `base`, e.g. name("g2_axioms") = "g2_axioms_p123_sabotage_tmp.py"."""
    return stem(base) + suffix


def own_glob() -> str:
    """The glob that matches every sabotage copy of this run and no other run's."""
    return f"*_{tag()}_sabotage_tmp*"


def outside(base: str, suffix: str = ".py") -> Path:
    """Where this process writes its sabotage copy of `base`: a temporary folder outside the checkout, removed at
    exit."""
    if not _dirs:
        _dirs.append(Path(tempfile.mkdtemp(prefix="custodes-sab-")))
        atexit.register(shutil.rmtree, _dirs[0], True)
    return _dirs[0] / name(base, suffix)


def stub(text: str, original: Path) -> str:
    """The source of a file that behaves as `text` would if it stood in the place of `original`: same `__file__`
    and, run as a script, the same first sys.path entry and argv[0]. It works run, or loaded from its path."""
    where = str(original.resolve())
    return (f"import sys\n__file__ = {where!r}\n"
            f"if __name__ == '__main__':\n"
            f"    sys.path[0] = {str(Path(where).parent)!r}\n    sys.argv[0] = __file__\n"
            f"exec(compile({text!r}, __file__, 'exec', dont_inherit=True), globals())\n")


def refuse_in(root: Path) -> None:
    """From here on, this process cannot open a *_sabotage_tmp*.py file for writing anywhere under `root`."""
    top = str(root.resolve()) + os.sep
    if top in _guarded:
        return
    _guarded.add(top)

    def hook(event: str, args: tuple[object, ...]) -> None:
        if event != "open" or not isinstance(args[0], str) or "_sabotage_tmp" not in args[0]:
            return
        flags = args[2]
        writes = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        path = os.path.abspath(args[0])
        if writes and path.endswith(".py") and path.startswith(top):
            raise PermissionError(f"sabotage copy inside the checkout: {path}; use tools/sabotage_tmp.py outside()")
    sys.addaudithook(hook)


def parts(argv: list[str]) -> frozenset[str]:
    """What a fault tool runs: "python" needs no Lean, "g2" asks Lean about the planted texts. `--part X` names one."""
    if "--part" not in argv:
        return frozenset({"python", "g2"})
    named = argv[argv.index("--part") + 1:][:1]
    if named not in (["python"], ["g2"]):
        raise SystemExit("--part takes python or g2")
    return frozenset(named)
