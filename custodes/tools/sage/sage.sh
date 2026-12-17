#!/usr/bin/env bash
# Run `sage -python ARGS...` from the pinned env, isolated from the project's 3.14t venv:
# a minimal environment (env -i) so PYTHONPATH, PYTHONHOME, VIRTUAL_ENV, PYTHONSTARTUP and any
# venv bin directory on PATH cannot leak in, and the working directory is the env itself.
# Usage: tools/sage/sage.sh -python script.py [args]   (stdin and stdout pass through)
#        tools/sage/sage.sh --version
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ -x "$SAGE_ENV/bin/sage" ] || die "sage env not installed; run tools/sage/install.sh"
# Resolve script arguments to absolute paths before we change directory.
args=()
for a in "$@"; do
  if [ -f "$a" ]; then args+=("$(cd "$(dirname "$a")" && pwd)/$(basename "$a")"); else args+=("$a"); fi
done
cd "$SAGE_ENV"
# The conda-forge `sage` launcher (10.10) has no `-python` flag; `sage -python` is the env's own
# interpreter, run here with -I (ignore PYTHON* variables and user site, no script dir on sys.path).
if [ "${args[0]:-}" = "-python" ]; then
  cmd=("$SAGE_ENV/bin/python" -I "${args[@]:1}")
else
  cmd=("$SAGE_ENV/bin/sage" "${args[@]}")
fi
exec env -i HOME="$HOME" LANG=C.UTF-8 TMPDIR="${TMPDIR:-/tmp}" \
  PATH="$SAGE_ENV/bin:/usr/bin:/bin" \
  CONDA_PREFIX="$SAGE_ENV" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  DOT_SAGE="$CUSTODIET_HOME/dot_sage" \
  "${cmd[@]}"
