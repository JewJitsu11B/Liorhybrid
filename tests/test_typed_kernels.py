"""
Shape, dtype and type checks on the fractional memory kernel and the CAL memory games.

The kernels carry jaxtyping annotations (static types for mypy, shapes and dtypes for jaxtyping).
They are not checked at run time in normal use; here each function is wrapped with
jaxtyping + beartype, so a wrong shape, dtype or type fails at the call instead of broadcasting
into a wrong answer.
"""
import os
import sys

import numpy as np
import pytest
import torch
from beartype import beartype
from jaxtyping import TypeCheckError, jaxtyped

from ..kernels import fractional_memory as fm

check = jaxtyped(typechecker=beartype)
term = check(fm.fractional_memory_term)
weight = check(fm.fractional_memory_weight)
kweights = check(fm.fractional_kernel_weights)
update = check(fm.update_history_buffer)


def field(nx=4, ny=4, d=3, dtype=torch.complex64):
    return torch.randn(nx, ny, d, d, dtype=dtype)


# ---------------------------------------------------------------- fractional memory kernel
def test_kernel_weights_shape():
    assert kweights(0.5, 7, 0.01).shape == (7,)


def test_memory_term_accepts_field_history():
    hist = [field() for _ in range(5)]
    out = term(hist, 0.5, 0.1, 0.01)
    assert out.shape == (4, 4, 3, 3)


def test_memory_term_rejects_mixed_shapes():
    # beartype samples ONE element of a list, so the type layer catches this only sometimes;
    # torch.stack inside the kernel catches it the rest of the time.  Either way it fails loudly.
    hist = [field(), field(nx=5)]                      # one state from a different grid
    with pytest.raises((TypeCheckError, RuntimeError)):
        term(hist, 0.5, 0.1, 0.01)


def test_memory_term_rejects_non_square_tensor_slot():
    hist = [torch.randn(4, 4, 3, 2, dtype=torch.complex64) for _ in range(3)]
    with pytest.raises(TypeCheckError):
        term(hist, 0.5, 0.1, 0.01)


def test_memory_term_rejects_integer_field():
    hist = [torch.ones(4, 4, 3, 3, dtype=torch.int64) for _ in range(3)]
    with pytest.raises(TypeCheckError):
        term(hist, 0.5, 0.1, 0.01)


def test_memory_weight_scalar_and_tensor_alpha():
    hist = [field() for _ in range(5)]
    w1 = weight(hist, 0.5, 0.1, 0.01)
    w2 = weight(hist, torch.tensor(0.5), 0.1, 0.01)
    assert w1.shape == () and torch.isclose(w1, w2)


def test_memory_weight_rejects_string_alpha():
    with pytest.raises(TypeCheckError):
        weight([field()], "0.5", 0.1, 0.01)


def test_update_history_buffer_keeps_shape():
    h = update([field()], field(), max_history=2)
    h = update(h, field(), max_history=2)
    assert len(h) == 2


def test_update_history_buffer_rejects_other_grid():
    with pytest.raises(TypeCheckError):
        update([field()], field(nx=8), max_history=4)


# ---------------------------------------------------------------- CAL memory games
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import cal_memory_games as games  # noqa: E402
import cal_memory_games_tests as gtests  # noqa: E402


def test_games_kernel_weights_order_zero_is_identity():
    w = check(games.kernel_weights)(0.0, 6)
    assert w.shape == (6,) and w[0] == 1.0 and not w[1:].any()


def test_games_memory_step_shapes():
    step = check(games.cal_memory)
    hist = np.ones((5, 3, 2, 2), complex)
    w = games.kernel_weights(0.5, 5)
    assert step(0.5, w, hist).shape == (3, 2, 2)
    with pytest.raises(TypeCheckError):
        step(0.5, w, hist[:4])                          # history one round short of the kernel
    with pytest.raises(TypeCheckError):
        step(0.5, w, np.ones((5, 3, 3, 2), complex))    # 3 actions where the game has 2


def test_games_born_readout_needs_complex_carrier():
    born = check(gtests.born_readout)
    assert born(np.ones((3, 2, 2), complex)).shape == (3, 2)
    with pytest.raises(TypeCheckError):
        born(np.ones((3, 2, 2)))                        # real array: not the carrier


def test_games_run_small_batch():
    run = check(gtests.run)
    B = 4
    cond = dict(k=np.array([0, 1, 2, 4]), g=np.zeros(B, int), ro=np.array([0, 1, 2, 1]),
                p0=np.full((B, 2), 0.5), kappa=np.zeros(B), ptype=np.zeros(B, int),
                t0=np.zeros(B, int), L=np.zeros(B, int))
    P, R, dead = run(cond, n=20)
    assert P.shape == (21, B, 2) and R.shape == (21, B, 2) and dead.shape == (B, 2)
