"""Names of the transient sabotage copies (*_sabotage_tmp) that fault tools and tests write into the checkout.

Every name carries a tag unique to the run that writes it: $CUSTODES_SABOTAGE_TAG when set (tests/conftest.py sets
it once per pytest process, so the tools that test starts share it), else `p<pid>`. Two suites running side by
side (the claw suite and pytest_lean, or a fault tool inside the self-test) therefore never write, read or
delete each other's copies, and a check that its own copies are gone looks only for its own tag. The suffix
`_sabotage_tmp` stays last in the stem, so every exclusion that matches `_sabotage_tmp` still matches.
"""
from __future__ import annotations

import os

ENV = "CUSTODES_SABOTAGE_TAG"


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
