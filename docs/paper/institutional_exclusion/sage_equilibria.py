"""SageMath cross-check: all Nash equilibria (pure and mixed) of the four games of Example 2.3
and of the burdened game for delta in a grid, computed by Sage's enumeration algorithm."""
from sage.all import QQ, matrix
from sage.game_theory.normal_form_game import NormalFormGame

R, S, T, P = QQ(5), QQ(-2), QQ(3), QQ(2)
PASS = FAIL = 0


def eqs(A, B):
    return NormalFormGame([matrix(QQ, A), matrix(QQ, B)]).obtain_nash(algorithm="enumeration")


def check(c, msg):
    global PASS, FAIL
    if c:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", msg)


def burdened(d):
    A = [[R - d, S - d], [T, P]]          # player 1 rows C, D
    B = [[R, T], [S, P]]                  # player 2 payoff, same indexing
    return A, B


# base game: (C,C), (D,D) and mixed with probability 2/3
E = eqs([[R, S], [T, P]], [[R, T], [S, P]])
check(len(E) == 3 and ((QQ(2) / 3, QQ(1) / 3), (QQ(2) / 3, QQ(1) / 3)) in [tuple(map(tuple, e)) for e in E], "base")
# uniform cost 4: same equilibria
E4 = eqs([[R - 4, S - 4], [T - 4, P - 4]], [[R - 4, T - 4], [S - 4, P - 4]])
check(sorted(map(str, E4)) == sorted(map(str, E)), "uniform cost")
# tax 4: unique (D,D)
Et = eqs([[R - 4, S - 4], [T, P]], [[R - 4, T], [S - 4, P]])
check([tuple(map(tuple, e)) for e in Et] == [((0, 1), (0, 1))], "tax")
for n in range(0, 17):
    d = QQ(n) / 4
    Ed = [tuple(map(tuple, e)) for e in eqs(*burdened(d))]
    if d > R - T:
        check(Ed == [((0, 1), (0, 1))], f"unique DD at {d}")
    elif d < R - T:
        q1 = (P - S + d) / (R - S - T + P)
        q2 = (P - S) / (R - S - T + P)
        check(len(Ed) == 3 and ((q2, 1 - q2), (q1, 1 - q1)) in Ed, f"three NE at {d}")
print(f"PASS={PASS} FAIL={FAIL}")
