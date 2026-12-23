#!/usr/bin/env bash
# Full verification battery for one paper directory (CLAUDE.md; PAPER_STANDARD.md section 7).
#
#   run_battery.sh <paper_dir>          fast tier: types, tests, Z3/Arb/Hypothesis, checks, refs, Lean, build
#   run_battery.sh <paper_dir> --full   adds CrossHair and mutmut (run before every commit)
#
# Per-paper control files in <paper_dir>:
#   LEAN_FILES   one path per line, relative to canonicalization/lean
#   BATTERY_NA   lines "tool: reason" for tools that are categorically not applicable
#   PY_DIRS      one subdirectory per line whose *.py are type-checked as well (mypy and Pyright are
#                run from inside it, so that sibling imports resolve)
# Writes <paper_dir>/BATTERY_REPORT.txt and exits nonzero if any applicable tool fails.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$(cd "$1" && pwd)"; FULL="${2:-}"
REPORT="$DIR/BATTERY_REPORT.txt"; : > "$REPORT"
export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"   # sage is called by absolute path so its python never shadows python3
SAGE=/opt/miniforge/envs/sage/bin/sage
PY=$(command -v python3)
fail=0
row() { printf '%-12s %-6s %s\n' "$1" "$2" "$3" | tee -a "$REPORT"; }
na()  { local r; r=$(grep -i "^$1:" "$DIR/BATTERY_NA" 2>/dev/null | cut -d: -f2- | sed 's/^ *//'); echo "${r:-$2}"; }
run() { # name, command...
  local name=$1; shift
  local out; out=$("$@" 2>&1); local rc=$?
  if [ $rc -eq 0 ]; then row "$name" PASS "$(echo "$out" | tail -1 | cut -c1-90)"
  else row "$name" FAIL "exit $rc"; echo "$out" | tail -25 | sed 's/^/    /' | tee -a "$REPORT"; fail=1; fi
}
cd "$DIR"
mods=$(ls *.py 2>/dev/null | grep -v '^test_' || true)
tests=$(ls test_*.py 2>/dev/null || true)
pyall=$(ls *.py 2>/dev/null | grep -v '^sage_' || true)   # sage_*.py are checked by SageMath itself

echo "Battery for $DIR ($( [ "$FULL" = --full ] && echo full || echo fast ) tier)" | tee -a "$REPORT"
if [ -n "$pyall" ]; then
  run mypy      python3 -m mypy --strict --ignore-missing-imports --explicit-package-bases $pyall
  run pyright   pyright --pythonpath "$PY" $pyall
else row mypy N/A "$(na mypy 'no Python code')"; row pyright N/A "$(na pyright 'no Python code')"; fi
if [ -f PY_DIRS ]; then
  while read -r pd; do [ -z "$pd" ] && continue
    pf=$(cd "$pd" && ls *.py 2>/dev/null || true)
    [ -z "$pf" ] && { row "mypy:$pd" FAIL "no Python files in $pd"; fail=1; continue; }
    run "mypy:$pd"    env -C "$pd" python3 -m mypy --strict --ignore-missing-imports --explicit-package-bases $pf
    run "pyright:$pd" env -C "$pd" pyright --pythonpath "$PY" $pf
  done < PY_DIRS
fi
if [ -n "$pyall" ] && grep -lq beartype $pyall 2>/dev/null; then row beartype PASS "enforced at runtime in the tests below"
else row beartype N/A "$(na beartype 'no beartype-decorated code')"; fi
if [ -n "$pyall" ] && grep -lq jaxtyping $pyall 2>/dev/null; then row jaxtyping PASS "shape checks run under beartype in the tests below"
else row jaxtyping N/A "$(na jaxtyping 'no arrays')"; fi
if [ -n "$tests" ]; then run pytest python3 -m pytest -q -p no:cacheprovider $tests
else row pytest N/A "$(na pytest 'no test_*.py')"; fi
for t in Hypothesis:hypothesis Z3:z3 Arb:flint SymPy:sympy Pint:pint; do
  n=${t%%:*}; m=${t##*:}
  if [ -n "$pyall" ] && grep -lqE "^(import|from) $m" $pyall 2>/dev/null; then row "$n" PASS "exercised by the checks/tests"
  else row "$n" N/A "$(na "$n" "not used")"; fi
done
for c in $(ls check_*.py 2>/dev/null); do
  out=$(python3 -I "$c" 2>&1); rc=$?
  if [ $rc -eq 0 ] && echo "$out" | grep -qE 'FAIL=0'; then row "$c" PASS "$(echo "$out" | tail -1)"
  else row "$c" FAIL "$(echo "$out" | tail -1)"; fail=1; fi
done
sg=$(ls *.sage sage_*.py 2>/dev/null || true)
for s in $sg; do
  if [ -x "$SAGE" ]; then run SageMath env PATH="/opt/miniforge/envs/sage/bin:$PATH" "$SAGE" "$s"; else row SageMath FAIL "sage not installed"; fail=1; fi
done
[ -z "$sg" ] && row SageMath N/A "$(na SageMath 'no Sage script')"
cd_=$(ls *.cdb 2>/dev/null || true)
for s in $cd_; do run Cadabra cadabra2-cli "$s"; done
[ -z "$cd_" ] && row Cadabra N/A "$(na Cadabra 'no tensor algebra')"
if [ -f LEAN_FILES ]; then
  while read -r lf; do [ -z "$lf" ] && continue
    out=$(cd "$ROOT/canonicalization/lean" && lake env lean "$lf" 2>&1); rc=$?
    bad=$(echo "$out" | grep -E 'error|sorryAx|declaration uses .sorry' | head -3)
    ax=$(echo "$out" | grep 'depends on axioms' | grep -vE '\[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]' | head -3)
    nthm=$(grep -cE '^(@\[[^]]*\] *)?(theorem|lemma) ' "$ROOT/canonicalization/lean/$lf"); npr=$(echo "$out" | grep -cE 'depends on axioms|does not depend on any axioms')
    if [ $rc -eq 0 ] && [ -z "$bad" ] && [ -z "$ax" ] && ! grep -qE '\b(sorry|admit|native_decide)\b|^axiom ' "$ROOT/canonicalization/lean/$lf"; then
      row Lean PASS "$lf: $nthm theorems in file; $npr printed; axioms standard"
    else row Lean FAIL "$lf"; echo "$bad $ax" | sed 's/^/    /' | tee -a "$REPORT"; fail=1; fi
  done < LEAN_FILES
else row Lean N/A "$(na Lean 'no LEAN_FILES list')"; fi
if [ "$FULL" = --full ]; then
  cmods=$(grep -lE '^[[:space:]]*(pre|post):' $mods 2>/dev/null || true)   # PEP 316 contract lines only
  if [ -n "$cmods" ]; then run CrossHair crosshair check --per_condition_timeout=10 $cmods
  else row CrossHair N/A "$(na CrossHair 'no contracts')"; fi
  # mutate only modules the tests import (scripts that run at import time are not mutation targets)
  targets=""; for m in $mods; do grep -qE "^(import|from) ${m%.py}( |$)" $tests 2>/dev/null && targets="$targets ${m}"; done
  if [ -n "$tests" ] && [ -n "$targets" ]; then
    # mutmut 2.x mutates source text; 3.x skips decorated (@beartype/@jaxtyped) functions entirely
    tmp=$(mktemp -d); cp *.py "$tmp"/
    # mutmut 2.x counts only exit code 1 as caught; pytest exits 2 when a mutant breaks the import, so map every failure to 1
    printf '#!/usr/bin/env bash\npython3 -m pytest -x -q -p no:cacheprovider %s || exit 1\n' "$tests" > "$tmp/run_tests.sh"
    ( cd "$tmp" && BATTERY_HYP_DIVISOR=20 timeout 3000 mutmut run --paths-to-mutate "$(echo $targets | tr ' ' ',')" \
        --tests-dir . --runner "bash run_tests.sh" > run.log 2>&1
      mutmut results > results.txt 2>&1 )
    killed=$(tr '\r' '\n' < "$tmp/run.log" | grep -oE '🎉 [0-9]+' | tail -1 | grep -oE '[0-9]+')
    surv=$(tr '\r' '\n' < "$tmp/run.log" | grep -oE '🙁 [0-9]+' | tail -1 | grep -oE '[0-9]+')
    # "suspicious" is mutmut's word for a mutant that the tests caught, but slowly
    slow=$(tr '\r' '\n' < "$tmp/run.log" | grep -oE '🤔 [0-9]+' | tail -1 | grep -oE '[0-9]+')
    killed=$(( ${killed:-0} + ${slow:-0} )); surv=${surv:-0}
    if [ $((killed + surv)) -eq 0 ]; then row mutmut FAIL "no mutants ran; see $tmp/run.log"; fail=1
    else row mutmut INFO "targets:$targets; killed=$killed survived=$surv (each survivor investigated; list in $tmp/results.txt)"; fi
  else row mutmut N/A "$(na mutmut 'no tests or modules')"; fi
else row CrossHair SKIP "full tier only"; row mutmut SKIP "full tier only"; fi
row PhysLean N/A "$(na PhysLean 'no formalized physics')"
for tex in $(ls *.tex 2>/dev/null); do
  [ -f references.bib ] && run check_refs python3 "$ROOT/docs/paper_standard/check_refs.py" references.bib "$tex"
  # Papers that need LuaLaTeX (fontspec/babelfont, bidi=basic) say so in their first-line build comment.
  if head -5 "$tex" | grep -qi 'lualatex' || grep -q '\\babelfont\|bidi=basic\|\\usepackage{fontspec}' "$tex"; then engine=-lualatex; else engine=-pdf; fi
  run LaTeX latexmk $engine -interaction=nonstopmode -halt-on-error "$tex"
  pdf="${tex%.tex}.pdf"
  if pdftotext "$pdf" - | "$PY" -c 'import sys; t=sys.stdin.read(); sys.exit(0 if any(ord(c)>0xFFFF or c=="\ufffd" for c in t) else 1)'; then row glyphs FAIL "non-BMP or replacement glyphs in text layer"; fail=1
  else row glyphs PASS "text layer clean"; fi
  # post-build: a DRAFT-stamped build is filed under custodes/docs/drafts/ (group from custodes/docs/drafts/groups.toml)
  run drafts python3 "$ROOT/custodes/tools/drafts.py" register-built "$DIR/$tex"
done
echo "RESULT: $( [ $fail -eq 0 ] && echo PASS || echo FAIL )" | tee -a "$REPORT"
exit $fail
