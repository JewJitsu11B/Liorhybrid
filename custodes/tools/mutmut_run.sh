#!/usr/bin/env bash
# Mutation testing of python/custodes_cert and gates/ with mutmut ([tool.mutmut] in pyproject.toml).
#
# Usage: tools/mutmut_run.sh [--fresh] [--stage-only] [--jobs N] [--stage DIR] [--plant-delete FILE:LINE]
#                            [--mutate FILE ...] [MUTANT_GLOB ...]
# --stage-only builds the staged tree (and a mutants/ copy of it) and exits 0 without running mutmut.
#
# mutmut names a mutant after its file path relative to the folder it runs in, and the tests import
# `custodes_cert.*` and `gates.*`. So the run happens in a staged tree, never in the checkout:
#     STAGE/custodes_cert   <- python/custodes_cert   (mutated)
#     STAGE/gates           <- gates/                 (mutated, fixtures copied but never mutated)
#     STAGE/tests           <- tests/
#     STAGE/pyproject.toml, STAGE/steps.toml
# There is deliberately no STAGE/python: the tests put REPO/python first on sys.path, and an unmutated
# copy there would shadow every mutant. mutmut then writes STAGE/mutants/ (its own copy plus results).
#
# MUTANT_GLOB limits the run to some mutants, e.g. 'custodes_cert.schema.*' (module by module).
# --fresh deletes STAGE/mutants first. Kill results are also deleted automatically whenever the stage key
# changes: `python -m custodes_cert.reuse stage-key STAGE` is a full sha256 over the staged sources AND the
# staged tests (attack A31: a test-only change, e.g. a deleted assertion, turns a killed mutant into a survivor,
# and mutmut would otherwise keep the old kill). The key is kept in STAGE/.stage_key.
# --plant-delete FILE:LINE deletes the one line equal to LINE from the staged copy of FILE (the planted fault
# of tools/mutmut_step.py: a deleted assertion must let a mutant survive). Refused unless it matches once.
# --mutate FILE (repeatable; a staged path such as gates/g8_scope.py) makes mutants of that file only; the others are
# copied as they are. Every staged test still runs and is still timed and matched to the functions it reaches, so the
# tests of a mutant are the same. Such a run cannot notice a file that works as written and breaks once mutmut has
# rewritten it, so it is for a run beside one without --mutate (the planted run of the smoke lane). Without it every
# staged file is mutated whatever the globs: for the lane's 12 mutants that was 152 of 210 s (22 Dec 2026).
# Out of scope by construction: python/check_*.py and every other randomized script (never staged).
#
# Heavy: runs under systemd-run with MemoryMax=40G, at most JOBS (default 4) mutant workers.
# Prints the wall time and the peak RSS of the scope; the full mutant table goes to STAGE/results.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${CUSTODES_PY:-$HOME/.venvs/custodes/bin/python}"
STAGE="${MUTMUT_STAGE:-$HOME/.cache/custodes-mutmut/stage}"
JOBS=4
FRESH=0
GLOBS=()
PLANT=""
MUTATE=()
STAGE_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fresh) FRESH=1; shift ;;
    --stage-only) STAGE_ONLY=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --plant-delete) PLANT="$2"; shift 2 ;;
    --mutate) MUTATE+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,28p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) GLOBS+=("$1"); shift ;;
  esac
done

mkdir -p "$STAGE"
if [ "$FRESH" = 1 ]; then rm -rf "$STAGE/mutants"; fi
rsync -a --delete --exclude __pycache__ "$ROOT/python/custodes_cert/" "$STAGE/custodes_cert/"
rsync -a --delete --exclude __pycache__ "$ROOT/gates/" "$STAGE/gates/"
# Only the suites that exercise custodes_cert and gates in-process are staged. The others test the python/
# scripts (test_scripts, test_shapes_*) or other tools' steps (beartype, crosshair, ...) and need files that
# are deliberately not staged; they could not kill a mutant here anyway.
# ci_needs.toml: tests/conftest.py reads it in pytest_collection_modifyitems (the CI markers); release_checklist_helper.py:
# tests/test_runner.py imports it. Left out, collection in the stage ended in an INTERNALERROR or an ImportError,
# mutmut's stats and clean runs failed, and all mutants stayed "not checked" (19 Dec 2026, 0.1.8.3 smoke lane).
# tests/test_smoke.py::test_the_mutation_stage_collects pins it.
STAGED_TESTS=(conftest.py ci_needs.toml release_checklist_helper.py test_runner.py test_gui.py 'test_mut_*.py' test_sat.py)
rm -rf "$STAGE/tests"; mkdir -p "$STAGE/tests"
for t in "${STAGED_TESTS[@]}"; do
  for f in "$ROOT"/tests/$t; do [ -f "$f" ] && cp -p "$f" "$STAGE/tests/"; done
done
[ -f "$ROOT/tests/__init__.py" ] && cp -p "$ROOT/tests/__init__.py" "$STAGE/tests/"
cp "$ROOT/pyproject.toml" "$ROOT/steps.toml" "$STAGE/"
rm -rf "$STAGE/python"
if [ "${#MUTATE[@]}" -gt 0 ]; then
  only=""
  for f in "${MUTATE[@]}"; do
    if [[ ! "$f" =~ ^[A-Za-z0-9_/]+\.py$ ]] || [ ! -f "$STAGE/$f" ]; then echo "mutate: $f is not a staged file" >&2; exit 2; fi
    only+="\"$f\", "
  done
  if [ "$(grep -cxF '[tool.mutmut]' "$STAGE/pyproject.toml")" != 1 ] || grep -q '^only_mutate' "$STAGE/pyproject.toml"; then
    echo "mutate: pyproject.toml needs one [tool.mutmut] table without only_mutate" >&2; exit 2
  fi
  sed -i "s#^\[tool\.mutmut\]\$#&\nonly_mutate = [${only%, }]#" "$STAGE/pyproject.toml"
fi
if [ -n "$PLANT" ]; then
  pf="${PLANT%%:*}"; pl="${PLANT#*:}"
  n=$(grep -cxF -- "$pl" "$STAGE/$pf" || true)
  if [ "$n" != 1 ]; then echo "plant-delete: line found $n times in $pf (need exactly 1)" >&2; exit 2; fi
  grep -vxF -- "$pl" "$STAGE/$pf" > "$STAGE/$pf.tmp"; mv "$STAGE/$pf.tmp" "$STAGE/$pf"
  echo "planted: deleted one line from $pf"
fi
KEY="$(PYTHONPATH="$ROOT/python" PYTHONDONTWRITEBYTECODE=1 "$PY" -m custodes_cert.reuse stage-key "$STAGE")"
# mutmut takes a file it only copied for unchanged from then on, so a kept stage is not reused under another limit
if [ "${#MUTATE[@]}" -gt 0 ]; then KEY+=" mutate ${MUTATE[*]}"; fi
if [ ! -f "$STAGE/.stage_key" ] || [ "$(cat "$STAGE/.stage_key")" != "$KEY" ]; then
  rm -rf "$STAGE/mutants"
  echo "mutmut: cache miss: staged sources or tests changed; previous kill results deleted"
fi
printf '%s\n' "$KEY" > "$STAGE/.stage_key"
# test_gui's one real step (G1) reads targets/custodes.toml, whose root ".." then resolves to the real
# checkout (read-only Lean scan). A symlink, not a copy: the target spans the 7.6 GB lean/ tree.
mkdir -p "$STAGE/mutants/tools"
ln -sfn "$ROOT/targets" "$STAGE/mutants/targets"
# tests/conftest.py loads tools/beartype_step.py by path. The claw itself is off for mutation testing: a mutant
# must be killed by a test's assertion, and the claw would also wrap every one of the ~15k mutant functions.
cp "$ROOT/tools/beartype_step.py" "$STAGE/mutants/tools/"
# and imports tools/sabotage_tmp.py for its guard against weakened copies in the checkout
cp "$ROOT/tools/sabotage_tmp.py" "$STAGE/mutants/tools/"
# tests/test_sat.py (mapped to custodes_cert.specs_sat and custodes_cert.sat, wave 3 integration) reads the SAT
# corpus, check_sat.py, the Lean and Rust sources and tools/sat. Symlinks to the checkout, read only: never
# python/custodes_cert, which would shadow every mutant (STAGE/mutants/python holds only these links).
mkdir -p "$STAGE/mutants/python"
for d in corpus faults check_sat.py; do ln -sfn "$ROOT/python/$d" "$STAGE/mutants/python/$d"; done
for d in lean rust; do ln -sfn "$ROOT/$d" "$STAGE/mutants/$d"; done
ln -sfn "$ROOT/tools/sat" "$STAGE/mutants/tools/sat"
export CUSTODES_MUTMUT_STAGE=1   # test_sat.py skips its checkout-subprocess tests (they cannot kill a mutant)
export CUSTODES_BEARTYPE_CLAW=0

if [ "$STAGE_ONLY" = 1 ]; then
  # Stage and stop, with the tree mutmut would copy into mutants/ (custodes_cert, gates, tests, the two TOML files)
  # already there, so the smoke lane can collect the staged tests in seconds (smoke.mutation_stage_problems).
  for d in custodes_cert gates tests; do rsync -a --delete --exclude __pycache__ "$STAGE/$d/" "$STAGE/mutants/$d/"; done
  cp "$STAGE/pyproject.toml" "$STAGE/steps.toml" "$STAGE/mutants/"
  echo "stage-only: staged in $STAGE"
  exit 0
fi
# The staged package lies in no checkout, so for its step decisions it would take the custodiet program that is installed
# beside this Python, which may be an older one: it gets the one of this checkout.
CUSTODIET_EXE="$ROOT/rust/target/release/custodiet"
if [ ! -x "$CUSTODIET_EXE" ] && ! (cd "$ROOT/rust" && cargo build --locked --release -p custodes-cli); then
  echo "mutmut: no $CUSTODIET_EXE, which decides the staged runner's verdicts, and it cannot be built" >&2; exit 2
fi
export CUSTODIET_EXE
cd "$STAGE"
"$PY" -c 'import sys, mutmut.__main__, libcst, coverage, setproctitle; assert not sys._is_gil_enabled(), "GIL on"'

start=$(date +%s.%N)
rc=0
# 3 threads for BLAS-style libraries inside each worker would oversubscribe: pin them to 1.
systemd-run --user --scope -q -p MemoryMax=40G --unit="custodes-mutmut-$$" -- \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /usr/bin/time -f 'peak_rss_kb=%M' -o "$STAGE/time.txt" \
  "$PY" -m mutmut run --max-children "$JOBS" "${GLOBS[@]}" || rc=$?
end=$(date +%s.%N)
"$PY" -m mutmut results --all true > "$STAGE/results.txt" 2>&1 || true
echo "wall_s=$(echo "$end - $start" | bc) $(cat "$STAGE/time.txt" 2>/dev/null | tail -1) rc=$rc"
grep -c ': survived' "$STAGE/results.txt" | sed 's/^/survived=/' || true
exit "$rc"
