"""The exit code of a run for the tests: the program of this checkout answers, as in a run. conftest.py builds it."""
from __future__ import annotations

from collections.abc import Sequence

from custodes_cert import runner, stepdecide


def exit_code(outcomes: Sequence[runner.StepOutcome], record: frozenset[str] = frozenset()) -> int:
    program = stepdecide.Program(stepdecide.own_program())
    code = runner._exit_code(program, outcomes, record)  # pyright: ignore[reportPrivateUsage]
    assert not program.problem, program.missing
    return code
