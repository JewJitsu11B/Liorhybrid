#!/usr/bin/env bash
# Runs tools/independent/cadabra/cadabra_worker.py in isolation: the system python3.12 (the interpreter the
# Ubuntu cadabra2 package is built for), `env -i` and `python -I`, so no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV,
# user site or venv PATH entry can reach it. Stdin and stdout pass through (one JSON request, one reply).
# sympy (needed by Cadabra's evaluate) comes from cadabra/.py312, made by tools/setup_env.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
exec env -i PATH=/usr/bin:/bin HOME="$HOME" LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  CADABRA_SYMPY="$root/cadabra/.py312" python3.12 -I "$here/cadabra_worker.py"
