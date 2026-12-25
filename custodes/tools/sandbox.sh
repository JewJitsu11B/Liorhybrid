#!/usr/bin/env bash
# Thin entry point for tools/sandbox.py (v0.1.8 step 6.1): run a command in the bubblewrap sandbox.
#   tools/sandbox.sh --profile build --cwd lean -- lake build Custodes custodes-policy custodes-budget custodes-decide
#   tools/sandbox.sh --profile producer -- <producer command>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"
exec env PYTHONDONTWRITEBYTECODE=1 "$py" "$here/sandbox.py" "$@"
