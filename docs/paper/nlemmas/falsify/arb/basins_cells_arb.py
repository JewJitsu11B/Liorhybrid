"""Certified brackets for the true basin shares of Figure 15 (replicator dynamics of Table 4).

The simplex is the triangle 0 <= h, s, h + s <= 1 in the coordinates h = x_Hare, s = x_Stag. It is covered by
dyadic squares; each square (a box of initial conditions) is integrated with the validated Taylor integrator of
games_arb.py (a-priori Picard enclosure, Lagrange remainder over the enclosure, one-sided Lipschitz bound by the
logarithmic infinity-norm of the Jacobian over the enclosure for the spread of the box) until the enclosure lies in
one of the trapping regions T_H, T_S, T_B proved in games_arb.py (then every point of the square in the simplex
flows to that vertex). Undecided squares are split, down to side 2^-KMAX. A square meets the triangle in its whole
area, half of it (diagonal squares, cut along a diagonal) or not at all, so the certified areas are exact rationals.
Result: certified lower bounds for the three basin shares, hence certified brackets [lower, 1 - other two lowers].
The printed caption values 53%, 34%, 13% are a grid estimate (certified as such in games_arb.py); this script
checks that they lie in the certified brackets. It does not decide the rounding of the true shares.
Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import sys
from fractions import Fraction

from flint import arb, ctx, fmpq

from games_arb import Box, region, step

KMAX: int = 9
PASSES: int = 0
FAILS: int = 0


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
        print("PASS", label)
    else:
        FAILS += 1
        print("FAIL", label)


def ball(mid: Fraction, rad: Fraction) -> arb:
    return arb(fmpq(mid.numerator, mid.denominator), fmpq(rad.numerator, rad.denominator))   # radius rounded up: a superset


def classify_box(h0: Fraction, s0: Fraction, rad: Fraction, tmax: float = 60.0) -> str | None:
    X: Box = (ball(h0, rad), ball(s0, rad))
    t = 0.0
    tau = arb("0.125")
    while t < tmax:
        lab = region(X)
        if lab is not None:
            return lab
        if bool(X[0].rad() > arb("0.05")):
            return None
        Y = step(X, tau)
        if Y is None:
            tau = tau / 2
            if bool(tau < arb("1e-4")):
                return None
            continue
        X = Y
        t += float(tau.mid())
        if bool(tau < arb("0.125")):
            tau = tau * 2
    return None


def main() -> None:
    ctx.prec = 80
    area: dict[str, Fraction] = {"Hare": Fraction(0), "Boar": Fraction(0), "Stag": Fraction(0)}
    k0 = 3
    todo: list[tuple[int, int, int]] = [(i, j, k0) for i in range(2 ** k0) for j in range(2 ** k0) if i + j < 2 ** k0]
    undecided = Fraction(0)
    covered = Fraction(0)
    while todo:
        nxt: list[tuple[int, int, int]] = []
        for i, j, k in todo:
            n = 2 ** k
            w = Fraction(1, n)
            a = w * w if i + j + 1 < n else w * w / 2            # i + j + 1 == n: the diagonal h + s = 1 cuts it in half
            lab = classify_box((i + Fraction(1, 2)) * w, (j + Fraction(1, 2)) * w, w / 2)
            if lab is not None:
                area[lab] += a
                covered += a
            elif k < KMAX:
                nxt.extend((2 * i + di, 2 * j + dj, k + 1) for di in (0, 1) for dj in (0, 1) if 2 * i + di + 2 * j + dj < 2 * n)
            else:
                undecided += a
                covered += a
        todo = nxt
    check(covered == Fraction(1, 2), "the squares tile the triangle exactly (total area 1/2)")
    share = {key: v * 2 for key, v in area.items()}
    und = undecided * 2
    print("certified lower bounds:", {key: f"{float(v):.4f}" for key, v in share.items()}, f"undecided {float(und):.4f}")
    lo = share
    hi = {key: 1 - sum((v for k2, v in share.items() if k2 != key), Fraction(0)) for key in share}
    for key in ("Hare", "Boar", "Stag"):
        print(f"  {key}: true basin share in [{float(lo[key]):.4f}, {float(hi[key]):.4f}]  (exact [{lo[key]}, {hi[key]}])")
    check(lo["Hare"] >= Fraction(4, 9) and lo["Boar"] >= Fraction(2, 7) and lo["Stag"] >= Fraction(1, 9),
          "cell bounds refine the trapping-region bounds 4/9, 2/7, 1/9")
    pct = {"Hare": 53, "Boar": 34, "Stag": 13}
    # the rounding cell [P - 1/2, P + 1/2)% of each printed percentage meets the certified bracket (consistency, not a proof of the rounding)
    check(all(Fraction(2 * p - 1, 200) <= hi[k] and lo[k] < Fraction(2 * p + 1, 200) for k, p in pct.items()),
          "the rounding cells of the printed 53%, 34%, 13% meet the certified brackets of the true shares")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
