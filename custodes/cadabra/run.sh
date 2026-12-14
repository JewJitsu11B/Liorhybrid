#!/usr/bin/env bash
# Run the Cadabra confirmation. Cadabra 2.4.5 (Ubuntu package cadabra2) ships a Python 3.12 module;
# it needs libgmpxx (apt: libgmpxx4ldbl) and sympy for Python 3.12 (installed here into .py312).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ ! -d "$here/.py312/sympy" ]; then
  python3.12 -m pip install -q --target "$here/.py312" sympy==1.14.0
fi
exec env -i PATH=/usr/bin:/bin HOME="$HOME" SETUPTOOLS_USE_DISTUTILS=stdlib \
  CUSTODES_TARGET_ROOT="${CUSTODES_TARGET_ROOT:-$(dirname "$here")}" CADABRA_SYMPY="$here/.py312" \
  python3.12 "$here/confirm_nonabelian.py"
