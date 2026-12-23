"""Fake runner: three exit codes."""


def _exit_code(n: int) -> int:
    if n == 1:
        return 1
    if n == 5:
        return 5
    return 0
