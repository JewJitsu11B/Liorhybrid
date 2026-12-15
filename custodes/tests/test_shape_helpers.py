"""The hand-written shape checks in check_refine.py and check_smith.py (jaxtyping cannot check nested
lists or sympy matrices, which carry no dtype). Each wrong shape must raise; the right one must pass."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import check_refine  # noqa: E402
import check_smith  # noqa: E402


def test_refine_right_shape_passes() -> None:
    assert check_refine.mat([[1, 2], [3, 4]], 2, 2).shape == (2, 2)
    assert check_refine.mat([], 0, 3).shape == (0, 3)


@pytest.mark.parametrize("rows", [
    [[1, 2, 3], [4]],            # uneven rows with the right total: sympy alone reshapes this silently
    [[1, 2], [3, 4], [5, 6]],    # too many rows
    [[1, 2], [3]],               # a short row
])
def test_refine_wrong_shape_raises(rows: list[list[int]]) -> None:
    with pytest.raises(ValueError, match="boundary matrix: expected 2x2"):
        check_refine.mat(rows, 2, 2)


def test_smith_right_shape_passes() -> None:
    check_smith.dims(sp.eye(3), 3, 3, "U")


@pytest.mark.parametrize("which", ["U", "Uinv", "V", "Vinv"])
def test_smith_wrong_transform_size_raises(which: str) -> None:
    A = sp.Matrix([[1, 2], [3, 4], [5, 6]])          # 3 x 2: U, Uinv must be 3 x 3, V, Vinv 2 x 2
    mats = {"U": sp.eye(3), "Uinv": sp.eye(3), "V": sp.eye(2), "Vinv": sp.eye(2)}
    mats[which] = sp.eye(4)
    with pytest.raises(ValueError, match=f"t: {which}: expected"):
        check_smith.verify("t", A, mats["U"], mats["Uinv"], mats["V"], mats["Vinv"], [1, 1])
