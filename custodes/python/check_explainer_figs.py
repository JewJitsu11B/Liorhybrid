"""Check that the explainer's torus figure matches the Lean data it depicts.

Regenerates docs/explainer/fig_torus.tex with gen_explainer_figs.py and compares it with the
committed file; checks the diagonal Wilson loops printed in the figure against the values the
Lean theorem `su2_wilson` states, and that the x and y values agree for g1 and g2 (as
`su2_x_conj`, `su2_y_conj` imply). Planted: a figure with an altered value is rejected.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
import io
import os
import re
import sys
from contextlib import redirect_stdout
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_explainer_figs as gen  # noqa: E402

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
        print("PASS", label)
    else:
        nfail += 1
        print("FAIL", label)


def main() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        gen.main()
    fresh = buf.getvalue()
    committed = gen.read("docs/explainer/fig_torus.tex")
    ok("fig_torus.tex is exactly what the generator produces from the Lean data", fresh == committed)

    rows = {lab: (a, b) for lab, a, b in re.findall(r"^(\$x\$|\$y\$|diagonal) & \$([^$]*)\$ & \$([^$]*)\$\\\\$", committed, re.M)}
    ok("figure has rows x, y, diagonal", set(rows) == {"$x$", "$y$", "diagonal"})
    lie = gen.read("lean/Custodes/Algebra/NonAbelianLieExamples.lean")
    w = re.search(rf"theorem su2_wilson : \(holQ su2_g1 0 torus_xy\)\.trace = {gen.Q} ∧\s*"
                  rf"\(holQ su2_g2 0 torus_xy\)\.trace = {gen.Q}", lie)
    if w is None:
        raise ValueError("theorem su2_wilson not found in NonAbelianLieExamples.lean")
    stated = (F(w.group(1)), F(w.group(3)))
    ok("su2_wilson values are real", F(w.group(2)) == 0 and F(w.group(4)) == 0)
    ok("diagonal row equals su2_wilson", tuple(map(F, rows["diagonal"])) == stated)
    ok("x row: g1 and g2 agree", rows["$x$"][0] == rows["$x$"][1])
    ok("y row: g1 and g2 agree", rows["$y$"][0] == rows["$y$"][1])
    ok("diagonal row: g1 and g2 differ", rows["diagonal"][0] != rows["diagonal"][1])
    ok("planted: a figure with an altered diagonal value does not match",
       fresh.replace("$-14/25$", "$-13/25$") != committed)

    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
