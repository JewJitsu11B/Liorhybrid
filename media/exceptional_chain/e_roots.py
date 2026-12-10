"""E6, E7, E8 root systems in D8 coordinates, restricted to a G2 Cartan plane.

E8 roots: +-e_i +- e_j, and 1/2(+-1, ..., +-1) with an even number of minus signs.
E7 = roots orthogonal to A = e7 + e8.  E6 = roots orthogonal to A and B = e6 - e7.
G2 Cartan plane: x1 + x2 + x3 = 0 inside span(e1, e2, e3), with the in-plane axes the
video already uses for the hexagram: SX = (e1 - e2)/sqrt2 and SY = n x SX, n = (1,1,1)/sqrt3.
Projected long roots have |p|^2 = 2 (six tips), short roots 2/3 (six inner points).
"""
from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

A_VEC = np.array([0, 0, 0, 0, 0, 0, 1, 1], float)
B_VEC = np.array([0, 0, 0, 0, 0, 1, -1, 0], float)
_n = np.ones(3) / np.sqrt(3)
_sx = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
_sy = np.cross(_n, _sx)
G2_PLANE: F = np.zeros((2, 8))
G2_PLANE[0, :3] = _sx
G2_PLANE[1, :3] = _sy

# expected restriction to the G2 plane: (per tip, per inner point, at the origin)
EXPECTED = {"E6": (1, 9, 12), "E7": (1, 15, 30), "E8": (1, 27, 72)}
COXETER_H = {"E6": 12, "E7": 18, "E8": 30}


def e8_roots() -> F:
    out: list[NDArray[np.float64]] = []
    for i, j in itertools.combinations(range(8), 2):
        for s, t in itertools.product((1.0, -1.0), repeat=2):
            v = np.zeros(8)
            v[i], v[j] = s, t
            out.append(v)
    for sg in itertools.product((0.5, -0.5), repeat=8):
        if sum(x < 0 for x in sg) % 2 == 0:
            out.append(np.array(sg))
    return np.array(out)


def subsystem(name: str) -> F:
    r = e8_roots()
    if name == "E8":
        return r
    keep = np.isclose(r @ A_VEC, 0)
    if name == "E6":
        keep &= np.isclose(r @ B_VEC, 0)
    return r[keep]


def restriction_counts(roots: F) -> tuple[int, int, int]:
    """(roots per long tip, roots per short inner point, roots at the origin)."""
    p = roots @ G2_PLANE.T
    sq = np.round((p ** 2).sum(1), 9)
    tips, inner, orig = sq == 2, np.isclose(sq, 2 / 3), sq == 0
    assert tips.sum() + inner.sum() + orig.sum() == len(roots)
    per_tip = {tuple(np.round(x, 6)) for x in p[tips]}
    per_in = {tuple(np.round(x, 6)) for x in p[inner]}
    assert len(per_tip) == 6 and len(per_in) == 6
    return int(tips.sum()) // 6, int(inner.sum()) // 6, int(orig.sum())


def simple_roots(roots: F) -> F:
    f = np.array([1, 2.1, 3.3, 4.7, 5.2, 6.9, 7.4, 8.8]) * 1.0 + 0.013 * np.arange(8) ** 2
    pos = roots[roots @ f > 0]
    sums = {tuple(np.round(a + b, 6)) for a, b in itertools.combinations(pos, 2)}
    return np.array([r for r in pos if tuple(np.round(r, 6)) not in sums])


def coxeter_plane(roots: F, h: int) -> F:
    """Orthonormal basis (2 x 8) of the Coxeter plane: the e^{2 pi i/h} eigenplane of the Coxeter element."""
    c = np.eye(8)
    for a in simple_roots(roots):
        c = c @ (np.eye(8) - 2 * np.outer(a, a) / (a @ a))
    ev, vec = np.linalg.eig(c)
    k = int(np.argmin(np.abs(ev - np.exp(2j * np.pi / h))))
    p1, p2 = vec[:, k].real.copy(), vec[:, k].imag.copy()
    p1 /= np.linalg.norm(p1)
    p2 -= (p2 @ p1) * p1
    p2 /= np.linalg.norm(p2)
    return np.stack([p1, p2])


def plane_path(p0: F, p1: F, t: float) -> F:
    """Geodesic between two planes in R^8 (principal angles), oriented so t = 0 gives p0 exactly."""
    u, s, vt = np.linalg.svd(p0 @ p1.T)
    a = u.T @ p0
    b = vt @ p1
    s = np.clip(s, -1.0, 1.0)
    th = np.arccos(s)
    rows = []
    for k in range(2):
        if th[k] < 1e-9:
            rows.append(a[k])
            continue
        q = b[k] - s[k] * a[k]
        q /= np.linalg.norm(q)
        rows.append(np.cos(t * th[k]) * a[k] + np.sin(t * th[k]) * q)
    return u @ np.array(rows)


def has_symmetry(pts: F, h: int) -> bool:
    """The projected set is invariant under rotation by 2 pi / h."""
    c, s_ = np.cos(2 * np.pi / h), np.sin(2 * np.pi / h)
    rot = pts @ np.array([[c, s_], [-s_, c]])
    key = {tuple(np.round(x, 5)) for x in pts}
    return all(tuple(np.round(x, 5)) in key for x in rot)


def ring_counts(roots: F, plane: F) -> list[int]:
    r = np.round(np.linalg.norm(roots @ plane.T, axis=1), 6)
    return [int((r == v).sum()) for v in sorted(set(r))]


if __name__ == "__main__":
    for nm in ("E6", "E7", "E8"):
        R = subsystem(nm)
        c = restriction_counts(R)
        rc = ring_counts(R, coxeter_plane(R, COXETER_H[nm]))
        print(nm, len(R), c, "simple:", len(simple_roots(R)), "Coxeter rings:", rc)
        assert c == EXPECTED[nm]
        assert all(k % COXETER_H[nm] == 0 for k in rc) and sum(rc) == len(R)
        assert has_symmetry(R @ coxeter_plane(R, COXETER_H[nm]).T, COXETER_H[nm])
