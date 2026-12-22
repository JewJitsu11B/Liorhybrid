"""Fake api: families, re-check scripts and trust ceilings."""

FAMILY = {
    "Q.good": "FA",
    "Q.no_lean": "FA",
    "Q.no_recheck": "FB",
    "Q.no_z3": "FA",
    "Q.no_rust_form": "FA",
    "Q.no_rust_recheck": "FA",
    "Q.no_fault": "FA",
    "Q.no_conditions": "FA",
    "Q.cond_uncovered": "FA",
    "Q.low_kill": "FLOW",
    "Q.survivor": "FSURV",
    "Q.unmeasured": "FNONE",
}
PY_RECHECKS = {"FA": "check_fa.py", "FLOW": "check_fa.py", "FSURV": "check_fa.py", "FNONE": "check_fa.py"}
LABELS = frozenset({"kernel"})


def family(sid: str) -> str:
    return FAMILY[sid]


CEILING = {
    "check": frozenset({"kernel"}),
    "bad": frozenset(LABELS),
}
