"""Sabotage for the DECLLEDGER G0 cases: each new check is removed in a copy of the function that holds it, and
the case that plants its fault must then stop being refused (it passes), while the unsabotaged code refuses it.
A check whose removal leaves its case refused is not tested by that case.

What decides is Lean (custodes-decide), and a check cannot be taken out there without breaking a proof. What it judges are
facts that Python reads. So for those checks the fact is no longer read (a constant stands in its place), which must let
the fault through in the same way: the decision rests on that fact and on nothing beside it.

The copy is made from the function's own source (inspect.getsource), one exact text replacement that must
apply, compiled into the module's namespace and swapped in with monkeypatch."""
from __future__ import annotations

import inspect
import sys
import textwrap
from pathlib import Path
from types import FunctionType, ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import declledger_check as chk  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from custodes_cert import declcert, declledger as dl  # noqa: E402

CASES = REPO / "gates" / "fixtures" / "declledger"

Mut = tuple[ModuleType, str, str, str]      # module, qualified function, old text, new text

SIG = (dl, "open_ledger", "if not v.ok:", "if False:")
CHAIN = [(dl, "open_ledger", "if m.group(3) != prev:", "if False:"),
         (dl, "open_ledger", 'o.get("prev") != prev or canonical(o).encode() != ln', "False"),
         (dl, "open_ledger", "if prev != head.last:", "if False:")]
TRUNC = [(dl, "open_ledger", "if len(lines) < head.count:", "if False:"),
         (dl, "open_ledger", "for i in range(head.count):", "for i in range(min(head.count, len(lines))):"),
         (dl, "open_ledger", "if prev != head.last:", "if False:")]
CERT = (dl, "Ledger.file_now", "sha256_file(self.store.parent / self.batches[seq][0])", "self.batches[seq][1]")
ROLLBACK = (dl, "open_ledger", "if head.counter < cp.counter:", "if False:")
FORK = (dl, "open_ledger", "if head.counter == cp.counter and hid != cp.head_id:", "if False:")
REVOKED = (dl, "key_lines", "decide.flag(k in lg.revoked)", '"0"')
PROPAGATE = (dl, "key_lines", "decide.counted(places)", '"0"')
LATE = (dl, "key_lines", "N {decide.opt(seq)}", "N {decide.opt(seq and at[k] + 1)}")       # as if in the order of the list
TOLD = (dl, "_told", "if at != str(lg.cert_seq(k)):", "if False:")      # the line in the answer is then another one too
TYPE = (declcert, "node_key", "([list(n), k, t, v] for n, k, t, v in members)", "([list(n), k, v] for n, k, t, v in members)")
DEPS = (declcert, "node_key", '"deps": sorted(set(dep_keys))', '"deps": []')
POLICY = (declcert, "node_key", 'node["policy"] = policy', "pass")
DEF_AX = [(g3, "changed_lines", "_row(ka, va), ", '_row("thm", va), '),
          (g3, "changed_lines", '"?" if f is None else', '"thm" if f is not None else')]
UNCERT_AX = (chk, "run_axioms_case", "if k in hits", "if hits is not None")
EQUAL = (chk, "equal_verdicts", "if cold.get(n) != incremental.get(n)]", "if False]")

# case -> the mutations that remove the check it plants a fault for
SABOTAGE: dict[str, list[Mut]] = {
    "fail_forged_head": [SIG],
    "fail_unknown_key": [SIG],
    "fail_foreign_rebuild": [SIG],
    "fail_entry_altered": CHAIN,
    "fail_truncated": TRUNC,
    "fail_cert_file_hash": [CERT],
    "fail_rollback": [ROLLBACK],
    "fail_fork": [FORK],
    "fail_revoked": [REVOKED],
    "pass_revoked_nothing_else": [PROPAGATE],      # a pass case: without propagation, dependents are reused
    "fail_dependency_after_dependent": [LATE, TOLD],
    "fail_dependency_never_certified": [PROPAGATE],
    "fail_type_changed": [TYPE],
    # binding through dependency keys and propagation in the plan both catch this one; removing both is needed
    "fail_dep_value_changed": [DEPS, PROPAGATE],
    "fail_policy_widened": [POLICY],
    "fail_policy_soft": [POLICY],
    "fail_definition_axiom": DEF_AX,
    "fail_uncertified_axiom": [UNCERT_AX],
    "fail_stale_certificate": [EQUAL],
}


def sabotage(monkeypatch: pytest.MonkeyPatch, muts: list[Mut]) -> None:
    by_fn: dict[tuple[int, str], list[Mut]] = {}
    for m in muts:
        by_fn.setdefault((id(m[0]), m[1]), []).append(m)
    for group in by_fn.values():
        mod, qual = group[0][0], group[0][1]
        owner: object = mod
        parts = qual.split(".")
        for p in parts[:-1]:
            owner = getattr(owner, p)
        fn = getattr(owner, parts[-1])
        src = textwrap.dedent(inspect.getsource(fn))
        for _, _, old, new in group:
            assert src.count(old) == 1, f"sabotage text not found once in {qual}: {old!r}"
            src = src.replace(old, new)
        ns: dict[str, object] = {}
        exec(compile(src, f"<sabotaged {qual}>", "exec"), mod.__dict__, ns)
        new_fn = ns[parts[-1]]
        assert isinstance(new_fn, FunctionType)
        monkeypatch.setattr(owner, parts[-1], new_fn)


def verdict(case: str) -> tuple[int, list[str]]:
    rep = chk.run_case(CASES / case / "case.toml")
    return (0 if not rep.findings else 1), list(rep.findings)


def test_every_case_is_sabotaged() -> None:
    cases = {p.name for p in CASES.iterdir() if p.is_dir() and not p.name.startswith("_")}
    fails = {c for c in cases if c.startswith("fail_")}
    assert fails <= set(SABOTAGE), f"fail cases with no sabotage: {sorted(fails - set(SABOTAGE))}"


@pytest.mark.parametrize("case", sorted(SABOTAGE))
def test_check_removed_lets_the_fault_through(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    want_fail = case.startswith("fail_")
    code, found = verdict(case)
    assert code == (1 if want_fail else 0), (case, found)
    sabotage(monkeypatch, SABOTAGE[case])
    code, found = verdict(case)
    if want_fail:
        assert code == 0, f"{case}: still refused with its check removed: {found}"
    else:
        assert code == 1, f"{case}: still passes with its check removed"


@pytest.mark.parametrize("muts", [[DEPS], [PROPAGATE]], ids=["binding only", "propagation only"])
def test_dependency_change_is_caught_twice(muts: list[Mut], monkeypatch: pytest.MonkeyPatch) -> None:
    """Defense in depth: either of the two checks alone still refuses fail_dep_value_changed."""
    sabotage(monkeypatch, muts)
    assert verdict("fail_dep_value_changed")[0] == 1
