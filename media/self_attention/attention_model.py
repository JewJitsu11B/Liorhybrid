"""A small, exact single-head causal attention, used to draw chapter 1 from real numbers.

Every array is annotated with jaxtyping shapes and checked at runtime by beartype.
"""
from __future__ import annotations

import numpy as np
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

TOKENS = ["the", "cat", "sat", "on", "the", "mat"]
D_MODEL = 8
D_HEAD = 4
SEED = 7


@jaxtyped(typechecker=beartype)
def embed(n: int, d: int = D_MODEL, seed: int = SEED) -> Float[np.ndarray, "n d"]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@jaxtyped(typechecker=beartype)
def projections(d: int = D_MODEL, h: int = D_HEAD, seed: int = 2, scale: float = 3.0
                ) -> tuple[Float[np.ndarray, "d h"], Float[np.ndarray, "d h"], Float[np.ndarray, "d h"]]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(3, d, h)) * scale / np.sqrt(d)
    return w[0], w[1], w[2]


@jaxtyped(typechecker=beartype)
def rotary(x: Float[np.ndarray, "n h"], base: float = 10.0) -> Float[np.ndarray, "n h"]:
    """RoPE: rotate each 2D slice (x[2k], x[2k+1]) at position m by m * base^(-2k/h)."""
    n, h = x.shape
    out = x.copy()
    for k in range(h // 2):
        theta = base ** (-2 * k / h)
        ang = np.arange(n) * theta
        c, s = np.cos(ang), np.sin(ang)
        a, b = x[:, 2 * k], x[:, 2 * k + 1]
        out[:, 2 * k], out[:, 2 * k + 1] = c * a - s * b, s * a + c * b
    return out


@jaxtyped(typechecker=beartype)
def causal_mask(n: int) -> Bool[np.ndarray, "n n"]:
    return np.tril(np.ones((n, n), dtype=bool))


@jaxtyped(typechecker=beartype)
def softmax_rows(s: Float[np.ndarray, "n n"], mask: Bool[np.ndarray, "n n"]) -> Float[np.ndarray, "n n"]:
    z = np.where(mask, s, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@jaxtyped(typechecker=beartype)
def attention(x: Float[np.ndarray, "n d"], use_rope: bool = True) -> dict[str, np.ndarray]:
    wq, wk, wv = projections(x.shape[1])
    q, k, v = x @ wq, x @ wk, x @ wv
    if use_rope:
        q, k = rotary(q), rotary(k)
    scores = q @ k.T / np.sqrt(q.shape[1])
    mask = causal_mask(x.shape[0])
    weights = softmax_rows(scores, mask)
    return dict(q=q, k=k, v=v, scores=scores, mask=mask, weights=weights, out=weights @ v)


def demo() -> dict[str, np.ndarray]:
    return attention(embed(len(TOKENS)))


if __name__ == "__main__":
    r = demo()
    assert np.allclose(r["weights"].sum(axis=1), 1.0)
    assert np.all(r["weights"][~r["mask"]] == 0.0)
    print(np.round(r["weights"], 3))
