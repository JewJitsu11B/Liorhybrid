#!/usr/bin/env bash
# Run the Cadabra confirmation. Cadabra 2.4.5 (Ubuntu package cadabra2) ships a Python 3.12 module;
# it needs libgmpxx (apt: libgmpxx4ldbl) and sympy for Python 3.12, which comes from the one shared folder
# tools/independent/cadabra/build_env.sh builds from its hashed lock (pinning audit item 10).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sympy_dir="$(bash "$here/../tools/independent/cadabra/build_env.sh")"
exec env -i PATH=/usr/bin:/bin HOME="$HOME" SETUPTOOLS_USE_DISTUTILS=stdlib PYTHONDONTWRITEBYTECODE=1 \
  CUSTODES_TARGET_ROOT="${CUSTODES_TARGET_ROOT:-$(dirname "$here")}" CADABRA_SYMPY="$sympy_dir" \
  python3.12 "$here/confirm_nonabelian.py"
