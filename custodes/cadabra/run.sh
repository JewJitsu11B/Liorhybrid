#!/usr/bin/env bash
# Run the Cadabra confirmation. Cadabra 2.4.5 (Ubuntu package cadabra2) ships a Python 3.12 module;
# it needs libgmpxx (apt: libgmpxx4ldbl) and sympy for Python 3.12. sympy comes from .py312 beside this file, else
# from the folder tools/setup_env.sh shares between checkouts, else it is installed into .py312.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sympy="$here/.py312"
shared="${XDG_CACHE_HOME:-$HOME/.cache}/custodes/cadabra-py312"
if [ ! -d "$sympy/sympy" ]; then
  if [ -d "$shared/sympy" ]; then
    sympy="$shared"
  else
    python3.12 -m pip install -q --target "$sympy" sympy==1.14.0
  fi
fi
exec env -i PATH=/usr/bin:/bin HOME="$HOME" SETUPTOOLS_USE_DISTUTILS=stdlib PYTHONDONTWRITEBYTECODE=1 \
  CUSTODES_TARGET_ROOT="${CUSTODES_TARGET_ROOT:-$(dirname "$here")}" CADABRA_SYMPY="$sympy" \
  python3.12 "$here/confirm_nonabelian.py"
