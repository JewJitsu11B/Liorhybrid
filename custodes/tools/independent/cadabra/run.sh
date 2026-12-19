#!/usr/bin/env bash
# Runs tools/independent/cadabra/cadabra_worker.py in isolation: the system python3.12 (the interpreter the
# Ubuntu cadabra2 package is built for), `env -i` and `python -I`, so no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV,
# user site or venv PATH entry can reach it. Stdin and stdout pass through (one JSON request, one reply).
#
# sympy (needed by Cadabra's evaluate) comes from one directory:
#   $CUSTODES_CADABRA_SYMPY                      if set, and then only it (no fallback)
#   otherwise the folder build_env.sh makes from requirements-py312.txt (sympy and mpmath with hashes), keyed
#   by that lock's sha256 and shared by every checkout (pinning audit item 10). The older unkeyed locations
#   (cadabra/.py312, ~/.cache/custodes/cadabra-py312) are no longer used.
# Before a shared directory existed, a fresh worktree ran every claim without sympy (v0.1.8.1 battery, 14 claims
# failed with ModuleNotFoundError). A missing sympy is refused here, before any claim runs, with exit 3 and the
# remedy.
#
#   bash run.sh            the worker (JSON on stdin, reply on stdout)
#   bash run.sh --probe    the tool probe: prints the cadabra2 package version only if cadabra2 AND sympy
#                          import in exactly the worker's environment; otherwise a reason on stderr, exit 3
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
shared="$(bash "$here/build_env.sh" --path)"

if [ -n "${CUSTODES_CADABRA_SYMPY:-}" ]; then
  candidates=("$CUSTODES_CADABRA_SYMPY")
else
  candidates=("$shared")
fi
sympy_dir=""
for d in "${candidates[@]}"; do
  if [ -d "$d/sympy" ]; then sympy_dir="$d"; break; fi
done
if [ -z "$sympy_dir" ]; then
  echo "cadabra: no sympy for Python 3.12 in ${candidates[*]}; run   bash tools/independent/cadabra/build_env.sh   (or tools/setup_env.sh; it fills $shared)" >&2
  exit 3
fi

run_iso() {
  env -i PATH=/usr/bin:/bin HOME="$HOME" LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    CADABRA_SYMPY="$sympy_dir" python3.12 -I "$@"
}

if [ "${1:-}" = "--probe" ]; then
  run_iso -c 'import os, sys; sys.path[:0] = ["/usr/lib/python3/dist-packages", os.environ["CADABRA_SYMPY"]]; import sympy, cadabra2' \
    || { echo "cadabra: cadabra2 or sympy does not import with sympy from $sympy_dir" >&2; exit 3; }
  exec dpkg-query -W -f='${Version}' cadabra2
fi
exec env -i PATH=/usr/bin:/bin HOME="$HOME" LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  CADABRA_SYMPY="$sympy_dir" python3.12 -I "$here/cadabra_worker.py"
