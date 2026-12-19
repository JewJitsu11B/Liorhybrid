#!/bin/bash
# The CI job of .github/workflows/custodes-ci.yml, runnable the same way on any checkout:
#   1. mypy and 2. Pyright exactly as the battery's steps run them (tools/typecheck_step.py over pyproject.toml's
#      [tool.mypy] / [tool.pyright], strict); any error reported by either fails the job;
#   3. the regression tests that need no Lean build, no GPU and no signing key:
#      pytest -m "not lean and not gpu and not signing" (markers: pyproject.toml; the files that need them:
#      tests/ci_needs.toml, applied by tests/conftest.py). The skipped files are listed in the summary.
# Every part runs even when an earlier one failed; the exit is 1 if any failed, 2 if a part could not run.
#
#   tools/ci_pytest.sh [--out DIR] [PYTEST_ARGS...]
#
# CUSTODES_PYTHON names the interpreter (default: python3). --out keeps the checkers' result JSON and the pytest
# log there (default: a temporary folder). Nothing here builds Lean, signs, or reads a key.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/.." && pwd)"
PY="${CUSTODES_PYTHON:-python3}"
out=""
if [ "${1:-}" = "--out" ]; then out="$2"; shift 2; fi
[ -n "$out" ] || out="$(mktemp -d)"
mkdir -p "$out"
cd "$root" || exit 2
export PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1
MARKERS="not lean and not gpu and not signing"
declare -A res
worst=0
note() { [ "$1" -gt "$worst" ] && worst=$1; }
for checker in mypy pyright; do
  echo "::group::$checker (tools/typecheck_step.py $checker)"
  "$PY" tools/typecheck_step.py "$checker" --result "$out/$checker.json"
  r=$?
  echo "::endgroup::"
  res[$checker]=$r
  case $r in 0) ;; 1) note 1 ;; *) note 2 ;; esac
done
echo "::group::pytest -m \"$MARKERS\""
"$PY" -m pytest -q -p no:cacheprovider -rfEs -m "$MARKERS" "$@" tests 2>&1 | tee "$out/pytest.log"
r=${PIPESTATUS[0]}
echo "::endgroup::"
res[pytest]=$r
case $r in 0) ;; 1) note 1 ;; *) note 2 ;; esac
echo "CI summary"
for k in mypy pyright pytest; do
  echo "  $k: exit ${res[$k]}"
done
echo "  test files skipped here (they need Lean, a GPU or a signing key):"
"$PY" - <<'PY'
import tomllib
for e in tomllib.load(open("tests/ci_needs.toml", "rb"))["file"]:
    only = f" ({len(e['tests'])} test(s) only)" if e.get("tests") else ""
    print(f"    tests/{e['path']} [{e['marker']}]{only}: {e['why']}")
PY
echo "CI $([ $worst = 0 ] && echo PASS || echo FAIL)"
exit $worst
